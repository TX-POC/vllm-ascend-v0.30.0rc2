#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HTTP-only capacity benchmark; edit Config defaults or pass --help for overrides.

No vLLM imports, service log parsing, or shared service filesystem are needed.
The primary window starts when every request has returned output and ends at
the earliest final-token arrival. All timestamps and counts come from clients.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from pathlib import Path

from benchmark_metrics import (
    linear_quantile,
    request_tpot_ms,
    summarize_decode_tps,
    summarize_hot_kv,
    summarize_overlap,
)


# Frequently changed workload configuration (batch is PER DP replica, not card).
@dataclasses.dataclass
class Config:
    base_url: str = "http://127.0.0.1:8080"
    pd_proxy: bool = False
    metadata_base_url: str = ""  # Matching backend for model metadata and tokenization.
    ignore_env_proxy: bool = False  # Bypass HTTP_PROXY etc.; unrelated to the PD Proxy.
    model: str = "glm"
    api_key: str = ""
    input_tokens: int = 130560  # Leave 512 output tokens within a 131072-token context.
    output_tokens: int = 512
    levels: tuple[int, ...] = (1, 2, 4, 8, 16)
    data_parallel_size: int = 8
    tensor_parallel_size: int = 1
    prompt_jsonl: str = ""  # Fixed-length reads the first record; varlen samples multiple rows.
    prompt_field: str = "question"
    dataset_length_policy: str = "truncate"  # or strict; short inputs fail.
    repeat_prompt: bool = False
    prefix_warmup: bool = True  # Requires APC + cached_tokens telemetry.
    measure_rounds: int = 1  # Independent measurement waves per target batch.
    hot_kv_stats: bool = False  # Collect existing D feedback for synchronized measurement waves only.
    warmup_rounds: int = 0  # Full-length request warmup, independent of APC.
    warmup_batch_size: int = 1  # Requests per DP in each warmup round.
    request_phase: str = "measure"  # Set warmup for a warmup-only run.
    tag_request_phase: bool = False  # Optional Proxy observation header; result records are always labelled.
    sync_decode_batch: bool = False  # Effective Proxy mode after discovery.
    cache_block_size: int = 128  # For APC verification; match the service setting.
    request_timeout: int = 3000
    result_dir: str = "scripts/result"
    check_tokens: bool = False  # Record input/output fingerprints for paired greedy runs.

    # Workload mode.
    varlen: bool = False

    # Variable-length settings, used only when varlen is enabled.
    min_input_tokens: int = 1
    max_input_tokens: int = 524288
    min_output_tokens: int = 512
    max_output_tokens: int = 1024
    max_model_len: int = 526336
    rank_token_budget: int = 532480
    rank_max_requests: int = 0  # 0 leaves request count unlimited.
    dataset_seed: int = 1021
    replay_plan: str = ""
    max_uncached_tokens: int = 512  # Per-request APC tolerance in variable-length mode.


CONTROL_TIMEOUT = 120
PROFILE_TIMEOUT = 300
REFRESH_SECONDS = 1.0
PROFILE_WARMUP_TOKENS = 8
DECODE_BATCH_PATH = "/v1/kvaf-decode-batch"
DECODE_STEP_REPORT_TIMEOUT = 12


class BenchmarkError(RuntimeError):
    pass


def sse_events(response):
    """Parse SSE framing, including comments and multiline data fields."""
    lines = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if lines:
                yield "\n".join(lines)
                lines.clear()
        elif line.startswith("data:"):
            lines.append(line[5:].removeprefix(" "))
    if lines:
        yield "\n".join(lines)


class Http:
    def __init__(self, config: Config):
        self.config = config
        hostname = urllib.parse.urlparse(config.base_url).hostname
        proxies = {} if config.ignore_env_proxy or hostname in ("localhost", "127.0.0.1", "::1") else None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))

    def request(
        self,
        path,
        payload=None,
        *,
        dp_rank=None,
        request_id=None,
        request_phase=None,
        decode_batch=None,
        timeout=CONTROL_TIMEOUT,
    ):
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        if dp_rank is not None and not self.config.pd_proxy:
            headers["X-data-parallel-rank"] = str(dp_rank)
        if request_id:
            headers["X-Request-Id"] = request_id
        if request_phase is not None:
            if request_phase not in ("measure", "warmup", "profile"):
                raise BenchmarkError("request_phase must be measure, warmup or profile")
            headers["X-KVAF-Request-Phase"] = request_phase
        if decode_batch is not None:
            headers["X-KVAF-Decode-Batch"] = json.dumps(decode_batch, separators=(",", ":"))
        body = json.dumps(payload, separators=(",", ":")).encode() if payload is not None else None
        request = urllib.request.Request(self.config.base_url.rstrip("/") + path, data=body, headers=headers)
        try:
            return self.opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read(2000).decode("utf-8", errors="replace")
            raise BenchmarkError(f"{request.full_url}: HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BenchmarkError(
                f"{request.full_url}: {exc}. Check --base-url and whether the service has finished starting."
            ) from exc

    def json(self, path, payload=None, **kwargs):
        with self.request(path, payload, **kwargs) as response:
            result = json.load(response)
        if not isinstance(result, dict) or result.get("error"):
            raise BenchmarkError(f"{path}: invalid response: {result!r}")
        return result

    def complete(
        self,
        prompt,
        max_tokens,
        request_id,
        dp_rank,
        observer=None,
        *,
        request_phase=None,
        decode_batch=None,
        cache_salt=None,
    ):
        """Return raw HTTP times and counts; SSE packets are never tokens."""
        if self.config.pd_proxy:
            dp_rank = None  # The proxy chooses the backend; its actual rank is unknown.
        request_phase = self.config.request_phase if request_phase is None else request_phase
        result = {
            "request_id": request_id,
            "request_phase": request_phase,
            "response_id": None,
            "response_id_consistent": True,
            "endpoint": "/v1/completions",
            "completion_prompt_index": 0,  # This client sends exactly one list[int] prompt.
            "dp_rank": dp_rank,
            "status": "error",
            "error": None,
            "start_ns": 0,
            "first_ns": None,
            "last_ns": None,
            "end_ns": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "cached_tokens": None,
            "token_events": [],
            "token_ids_complete": True,
        }
        if decode_batch is not None:
            result["decode_batch"] = dict(decode_batch)  # Requested membership; actual batch comes from D evidence.
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
            "return_token_ids": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }
        if cache_salt is not None:
            payload["cache_salt"] = cache_salt
        generated = [] if self.config.check_tokens else None
        try:
            done = False
            if request_phase not in ("measure", "warmup", "profile"):
                raise BenchmarkError("request_phase must be measure, warmup or profile")
            # Constructing the request body is included in HTTP latency consistently.
            result["start_ns"] = time.perf_counter_ns()
            with self.request(
                "/v1/completions",
                payload,
                dp_rank=dp_rank,
                request_id=request_id,
                request_phase=request_phase if self.config.tag_request_phase else None,
                decode_batch=decode_batch,
                timeout=self.config.request_timeout,
            ) as response:
                for data in sse_events(response):
                    now = time.perf_counter_ns()
                    if data == "[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise BenchmarkError(str(event["error"]))
                    response_id = event.get("id")
                    if isinstance(response_id, str) and response_id:
                        if result["response_id"] is None:
                            result["response_id"] = response_id
                        elif result["response_id"] != response_id:
                            result["response_id_consistent"] = False
                    usage = event.get("usage") or {}
                    for key in ("prompt_tokens", "completion_tokens"):
                        if key in usage:
                            value = usage[key]
                            if type(value) is not int or value < 0:
                                raise BenchmarkError(f"invalid usage.{key}: {value!r}")
                            result[key] = value
                    details = usage.get("prompt_tokens_details") or {}
                    if "cached_tokens" in details:
                        cached = details["cached_tokens"]
                        if type(cached) is not int or cached < 0:
                            raise BenchmarkError("invalid usage.prompt_tokens_details.cached_tokens")
                        result["cached_tokens"] = cached
                    choices = event.get("choices") or []
                    if len(choices) > 1:
                        raise BenchmarkError("expected exactly one completion choice")
                    if not choices:
                        continue
                    choice = choices[0]
                    ids = choice.get("token_ids")
                    has_ids = isinstance(ids, list) and all(type(token) is int and token >= 0 for token in ids)
                    if ids is not None and not has_ids:
                        raise BenchmarkError("invalid streamed token_ids")
                    has_output = bool(ids) if has_ids else bool(choice.get("text"))
                    if not has_output:
                        continue
                    if result["first_ns"] is None:
                        result["first_ns"] = now
                    result["last_ns"] = now
                    if has_ids:
                        if generated is not None:
                            generated.extend(ids)
                        result["token_events"].append([now, len(ids)])
                        if observer:
                            observer(request_id, len(ids))
                    else:
                        result["token_ids_complete"] = False
            if not done or result["first_ns"] is None:
                raise BenchmarkError("stream ended without output or terminal [DONE]")
            if result["prompt_tokens"] != len(prompt) or result["completion_tokens"] != max_tokens:
                raise BenchmarkError(
                    f"usage length mismatch: expected input={len(prompt)}, output={max_tokens}; "
                    f"received {result['prompt_tokens']}, {result['completion_tokens']}"
                )
            if result["cached_tokens"] is not None and result["cached_tokens"] > len(prompt):
                raise BenchmarkError("cached_tokens exceeds prompt length")
            if not result["token_ids_complete"]:
                raise BenchmarkError(
                    "streamed token_ids are required; SSE packet counts cannot measure generated tokens"
                )
            counted = sum(event[1] for event in result["token_events"])
            if counted != max_tokens:
                raise BenchmarkError(f"stream token IDs ({counted}) disagree with completion usage ({max_tokens})")
            if generated is not None:
                for key, ids in (("prompt", prompt), ("generated", generated)):
                    result[key + "_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            result["status"] = "ok"
        except Exception as exc:
            result["error"] = str(exc)
        finally:
            result["end_ns"] = time.perf_counter_ns()
            if observer:
                observer(request_id, None)
        return result


def tokenize(http: Http, text: str):
    result = http.json("/tokenize", {"model": http.config.model, "prompt": text, "add_special_tokens": False})
    tokens = result.get("tokens")
    if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
        raise BenchmarkError("/tokenize did not return a nonempty integer token list")
    return tokens


class PromptSource:
    def __init__(self, config: Config, http: Http):
        self.config = config
        self.seed = tokenize(http, " Ascend long context benchmark deterministic text payload.")
        self.symbols = list(dict.fromkeys(self.seed))[:2]
        if len(self.symbols) < 2:
            raise BenchmarkError("synthetic seed needs at least two distinct valid tokens")
        self.dataset = None
        if config.prompt_jsonl:
            with Path(config.prompt_jsonl).open(encoding="utf-8") as source:
                record = next((json.loads(line) for line in source if line.strip()), None)
            text = record.get(config.prompt_field) if isinstance(record, dict) else None
            if not isinstance(text, str) or not text:
                raise BenchmarkError(f"first JSONL record needs a nonempty {config.prompt_field!r} field")
            tokens = tokenize(http, text)
            if len(tokens) < config.input_tokens:
                raise BenchmarkError("JSONL input is too short; dataset mode never repeats or pads text")
            if config.dataset_length_policy == "strict" and len(tokens) != config.input_tokens:
                raise BenchmarkError("JSONL input length differs from input_tokens with strict policy")
            self.dataset = tokens[: config.input_tokens]

    def build(self, variant, length=None, *, synthetic=False):
        length = self.config.input_tokens if length is None else length
        if self.dataset is not None and not synthetic:
            return list(self.dataset[:length])
        if length < 32 or not 0 <= variant < 2**32:
            raise BenchmarkError("synthetic prompts need >=32 tokens and a 32-bit variant")
        # Encode variants immediately, avoiding accidental shared long prefixes.
        signature = [self.symbols[(variant >> bit) & 1] for bit in range(32)]
        rest = (self.seed * math.ceil((length - 32) / len(self.seed)))[: length - 32]
        return signature + rest

    def variant(self, rank, index):
        if self.config.repeat_prompt or self.dataset is not None:
            return rank * 65536
        return rank * 65536 + index


def distribution(values):
    if not values:
        return None
    ordered = sorted(values)

    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "min": ordered[0],
        "p50": linear_quantile(ordered, 0.5),
        "p75": linear_quantile(ordered, 0.75),
        "p90": linear_quantile(ordered, 0.9),
        "p95": linear_quantile(ordered, 0.95),
        "p99": linear_quantile(ordered, 0.99),
        "max": ordered[-1],
    }


def summarize_http(requests):
    good = [r for r in requests if r["status"] == "ok"]
    decode_tpot, existing_tpot = [], []
    for request in good:
        tpot = request_tpot_ms(request)
        if tpot is None:
            continue
        existing_tpot.append(tpot)
        decode_tpot.append((request["last_ns"] - request["first_ns"]) / 1e6 / (request["completion_tokens"] - 1))
    result = {
        "success": len(good),
        "failed": len(requests) - len(good),
        "ttft_ms": distribution([(r["first_ns"] - r["start_ns"]) / 1e6 for r in good]),
        "e2e_ms": distribution([(r["end_ns"] - r["start_ns"]) / 1e6 for r in good]),
        "request_tpot_ms": distribution(existing_tpot),
        "decode_tpot_ms": distribution(decode_tpot),
        "decode_tpot_basis": "(last-first output arrival)/(output tokens-1); requires tokens after the first SSE burst",
        "request_tpot_basis": "(last-first output arrival)/(output tokens-first SSE burst tokens)",
        "e2e_tps": None,
        "source": "client_http_arrival",
    }
    if good and len(good) == len(requests):
        elapsed = (max(r["end_ns"] for r in good) - min(r["start_ns"] for r in good)) / 1e9
        if elapsed > 0:
            result["e2e_tps"] = sum(r["completion_tokens"] for r in good) / elapsed
    return result


def scheduler_metrics(http: Http):
    if http.config.pd_proxy:
        return {"unavailable": "PD Proxy has no scheduler metrics endpoint"}
    try:
        with http.request("/metrics", timeout=2) as response:
            lines = response.read().decode().splitlines()
        result = {"running": 0.0, "waiting": 0.0}
        found = set()
        for line in lines:
            if not line or line.startswith("#"):
                continue
            name = line.split("{", 1)[0].split()[0]
            for key in result:
                if name == f"vllm:num_requests_{key}":
                    tail = line.rsplit("}", 1)[-1] if "}" in line else line[len(name) :]
                    result[key] += float(tail.split()[0])
                    found.add(key)
        return result if len(found) == 2 else {"unavailable": "running/waiting series absent"}
    except Exception as exc:
        return {"unavailable": str(exc)}


def format_table(headers, rows):
    widths = [max(map(len, column)) for column in zip(headers, *rows)]
    return [" | ".join(cell.rjust(width) for cell, width in zip(line, widths)) for line in (headers, *rows)]


class Reporter:
    def __init__(self, config: Config):
        self._lock = None
        self.directory = Path(config.result_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = (self.directory / ".benchmark.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                if self._lock.seek(0, os.SEEK_END) == 0:
                    self._lock.write(b"\0")
                    self._lock.flush()
                self._lock.seek(0)
                msvcrt.locking(self._lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.close()
            raise BenchmarkError("result-dir is already in use; wait for the active benchmark to finish") from error
        public_config = dataclasses.asdict(config)
        public_config["api_key"] = "***" if config.api_key else ""
        self.report = {
            "run_id": uuid.uuid4().hex,
            "started_at_ns": time.time_ns(),
            "config": public_config,
            "levels": [],
            "profiles": [],
            "status": "running",
            "request_phase_version": 1,
        }
        self.last_lines = 0
        # Replace both entry points before any request: a reader must never
        # mistake the previous final result for this round's live state.
        self.save()
        self.save(final=True)

    def close(self):
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def __del__(self):
        self.close()

    def save(self, *, final=False):
        if self._lock is None:
            raise BenchmarkError("reporter is closed; cannot overwrite a later benchmark")
        destination = self.directory / ("result.json" if final else "live.json")
        temporary = destination.with_name(f".{destination.name}.{self.report['run_id']}.tmp")
        try:
            temporary.write_text(json.dumps(self.report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def display(self, progress=None):
        proxy = self.report["config"].get("pd_proxy", False)
        varlen = self.report["config"].get("varlen", False)
        label = "Concurrency" if proxy or varlen else "BS/DP"
        headers = (
            label,
            "Success",
            "Decode Batch (Target/Actual per DP)",
            "TTFT (Mean/P50/P99, ms)",
            "E2E Mean (ms)",
            "Decode TPOT (Request P50/P90/P95/P99/Avg, ms/token)",
            "Decode TPS (Global/Avg)",
            "Valid Waves",
        )
        rows, hot_rows, details = [], [], []

        def value(item, key=None):
            if key and isinstance(item, dict):
                item = item.get(key)
            return f"{item:.3f}" if isinstance(item, (float, int)) else "N/A"

        def percentiles(stats, fields):
            return "/".join(value(stats if stats else {}, field) for field in fields)

        tps_by_level = self.report.get("decode_tps_by_level", {})
        for wave, row in enumerate(self.report["levels"], 1):
            http, overlap = row.get("http", {}), row.get("overlap", {})
            ttft = http.get("ttft_ms")
            first_steps = row.get("decode_batch_result", {}).get("ranks", {})
            actual = {rank: (data.get("first_step") or {}).get("cohort_requests") for rank, data in first_steps.items()}
            actual_text = "N/A"
            if actual and any(count is not None for count in actual.values()):
                counts = set(actual.values())
                actual_text = (
                    f"{next(iter(counts))} × {len(actual)} DP"
                    if len(counts) == 1
                    else ", ".join(
                        f"DP{rank}={count if count is not None else 'N/A'}" for rank, count in actual.items()
                    )
                )
            tps = tps_by_level.get(str(row["batch"]), {})
            target = row["batch"]
            if target == "varlen":
                counts = row["planned_requests_per_dp"]
                target = (
                    ", ".join(f"DP{rank}={count}" for rank, count in enumerate(counts)) if not proxy else "N/A"
                )
            rows.append(
                (
                    str(row.get("concurrency", row["batch"]) if proxy or varlen else row["batch"]),
                    str(http.get("success", 0)),
                    f"{target} / {actual_text}",
                    percentiles(ttft, ("mean", "p50", "p99")) if ttft else "N/A",
                    value(http.get("e2e_ms"), "mean"),
                    percentiles(http.get("decode_tpot_ms"), ("p50", "p90", "p95", "p99", "mean")),
                    f"{value(overlap.get('tps'))}/{value(overlap.get('avg_tps'))}",
                    str(tps.get("valid_waves", 0)),
                )
            )
            hot = row.get("hot_kv_hit_pct")
            if hot is not None:
                hot_rows.append((str(wave), percentiles(hot, ("p50", "p90", "p95", "p99")), str(hot["samples"])))
                if hot.get("reason"):
                    details.append(f"Wave {wave} | Hot KV | {hot['reason']}")
            if overlap.get("reason"):
                details.append(f"Wave {wave} | overlap | {overlap['reason']}")
            if self.report["config"].get("prefix_warmup") and http:
                cached = [r.get("cached_tokens") for r in row.get("requests", ())]
                details.append(f"Wave {wave} | prefix cached_tokens/request: {cached} | status={row.get('status')}")
            for error in dict.fromkeys(row.get("errors", ())):
                details.append(f"Wave {wave} | error: {error}")
        lines = format_table(headers, rows)
        if hot_rows:
            lines.extend(("", *format_table(("Wave", "Hot KV Hit (P50/P90/P95/P99, %)", "Hot KV N"), hot_rows)))
        lines.extend(details)
        if progress:
            lines.append(progress)
        if sys.stdout.isatty():
            if self.last_lines:
                print(f"\033[{self.last_lines}A\033[J", end="")
            columns = shutil.get_terminal_size().columns
            self.last_lines = sum(max(1, (len(line) + columns - 1) // columns) for line in lines)
        print("\n".join(lines), flush=True)


def validate_config(config):
    for name in ("base_url", "metadata_base_url"):
        value = getattr(config, name)
        if name == "metadata_base_url" and not value:
            continue
        parsed = urllib.parse.urlparse(value)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
            or parsed.username is not None
        ):
            raise BenchmarkError(f"{name} must be an HTTP(S) origin without credentials, /v1 or other path")
    if config.pd_proxy:
        if config.prefix_warmup and not config.varlen:
            raise BenchmarkError("PD Proxy does not support DP-directed prefix verification; use --no-prefix-warmup")
    elif config.metadata_base_url:
        raise BenchmarkError("--metadata-base-url requires --pd-proxy")
    for name in (
        "input_tokens",
        "output_tokens",
        "data_parallel_size",
        "tensor_parallel_size",
        "cache_block_size",
        "request_timeout",
    ):
        if getattr(config, name) <= 0:
            raise BenchmarkError(f"{name} must be positive")
    if config.replay_plan and not config.varlen:
        raise BenchmarkError("--replay-plan requires --varlen")
    if config.varlen:
        if not (config.prompt_jsonl or config.replay_plan):
            raise BenchmarkError("--varlen requires --prompt-jsonl or --replay-plan")
        if not config.pd_proxy and not config.prefix_warmup:
            raise BenchmarkError("Direct --varlen requires APC warmup")
        if config.sync_decode_batch:
            raise BenchmarkError("--varlen requires ordinary Proxy load balancing with synchronized Decode disabled")
        if min(config.max_uncached_tokens, config.rank_max_requests) < 0 or not (
            0 < config.min_input_tokens <= config.max_input_tokens
            and 0 < config.min_output_tokens <= config.max_output_tokens
            and min(config.max_model_len, config.rank_token_budget) > 0
        ):
            raise BenchmarkError("invalid variable-length ranges or token budget")
    if config.input_tokens < 32 or not config.levels or any(level <= 0 or level >= 65536 for level in config.levels):
        raise BenchmarkError("input_tokens must be >=32; levels must be nonempty and between 1 and 65535")
    if len(set(config.levels)) != len(config.levels):
        raise BenchmarkError("levels must not repeat")
    if config.dataset_length_policy not in ("truncate", "strict"):
        raise BenchmarkError("dataset_length_policy must be truncate or strict")
    if config.request_phase not in ("measure", "warmup"):
        raise BenchmarkError("request_phase must be measure or warmup")
    if config.measure_rounds <= 0:
        raise BenchmarkError("--measure-rounds must be positive")
    if config.hot_kv_stats and (not config.pd_proxy or config.request_phase != "measure"):
        raise BenchmarkError("--hot-kv-stats requires a synchronized PD Proxy measure run")
    if config.sync_decode_batch and not config.pd_proxy:
        raise BenchmarkError("--sync-decode-batch requires --pd-proxy")
    if (
        type(config.warmup_rounds) is not int
        or config.warmup_rounds < 0
        or type(config.warmup_batch_size) is not int
        or not 0 < config.warmup_batch_size < 65536
    ):
        raise BenchmarkError("warmup_rounds must be nonnegative; warmup_batch_size must be between 1 and 65535")


def discover_decode_batch(http, config, args):
    try:
        capability = http.json(DECODE_BATCH_PATH)
    except BenchmarkError as error:
        cause = error.__cause__
        if not isinstance(cause, urllib.error.HTTPError) or cause.code != 404 or args.sync_decode_batch:
            raise
        capability = {"enabled": False}  # Older ordinary PD proxies do not expose this endpoint.
    enabled = capability.get("enabled")
    if type(enabled) is not bool:
        raise BenchmarkError("invalid synchronized Decode capability from Proxy")
    if args.sync_decode_batch is not None and enabled != args.sync_decode_batch:
        raise BenchmarkError("benchmark option disagrees with synchronized Decode enabled on the Proxy")
    if config.hot_kv_stats and (not enabled or capability.get("hot_kv_reporting") is not True):
        raise BenchmarkError("--hot-kv-stats requires a synchronized Proxy and D with Hot KV stats support")
    if not enabled:
        return
    if capability.get("coordination") != "proxy" or capability.get("first_step_reporting") is not True:
        raise BenchmarkError("update Proxy and D to the synchronized Decode discovery and first-step protocol")
    dp = capability.get("dp_size")
    capacity = capability.get("max_batch_size")
    timeout = capability.get("timeout_seconds")
    if (
        type(dp) is not int
        or dp < 1
        or capability.get("tensor_parallel_size") != 1
        or type(capacity) is not int
        or capacity < 1
        or type(timeout) is not int
        or timeout < 1
    ):
        raise BenchmarkError("Proxy returned invalid D topology, scheduler capacity or timeout")
    if args.data_parallel_size is not None and args.data_parallel_size != dp:
        raise BenchmarkError(f"--data-parallel-size differs from D DP{dp} discovered through Proxy")
    if args.tensor_parallel_size is not None and args.tensor_parallel_size != 1:
        raise BenchmarkError("synchronized Decode requires D TP1")
    config.sync_decode_batch = True
    config.data_parallel_size = dp
    config.tensor_parallel_size = 1
    if not config.metadata_base_url:
        config.metadata_base_url = capability.get("metadata_base_url", "")
    if args.levels is None:
        config.levels = (1,)
    if args.request_timeout is None:
        config.request_timeout = max(config.request_timeout, timeout * 2)
    batches = [*config.levels, *([config.warmup_batch_size] if config.warmup_rounds else [])]
    if max(batches) > capacity:
        raise BenchmarkError(f"requested batch per D rank exceeds the discovered capacity of {capacity}")
    if config.request_timeout <= timeout:
        raise BenchmarkError("request-timeout must exceed the Proxy synchronized Decode timeout")


def read_first_decode_step(http, group, batch, dp_size, streams_ok, *, hot_kv_stats=False):
    deadline = time.monotonic() + DECODE_STEP_REPORT_TIMEOUT
    latest = {}
    while True:
        try:
            status = http.json(f"{DECODE_BATCH_PATH}/groups/{group}", timeout=2)
        except (BenchmarkError, ValueError) as error:
            return {**latest, "verification": latest.get("verification", "unavailable"), "failure": str(error)}
        ranks = status.get("ranks", {})
        steps = [ranks.get(str(rank), {}).get("first_step") for rank in range(dp_size)]
        latest = {**status, "verification": "unavailable"}
        if status.get("released") and all(step is not None for step in steps):
            matched = all(step["cohort_requests"] == batch and step["scheduled_requests"] == batch for step in steps)
            latest["verification"] = "matched" if matched else "batch_mismatch"
            reports = status.get("hot_kv", {}).get("rank_samples", {})
            if not hot_kv_stats or all(str(rank) in reports for rank in range(dp_size)):
                return latest
        if not streams_ok or status.get("failure") or time.monotonic() >= deadline:
            return latest
        time.sleep(min(REFRESH_SECONDS, max(0, deadline - time.monotonic())))


def preflight(http, config, *, output_tokens=None):
    models = http.json("/v1/models").get("data", [])
    model = next((row for row in models if isinstance(row, dict) and row.get("id") == config.model), None)
    if model is None:
        raise BenchmarkError(f"model {config.model!r} is absent from /v1/models")
    max_model_len = model.get("max_model_len")
    if config.varlen:
        if type(max_model_len) is int and max_model_len > 0:
            return min(max_model_len, config.max_model_len)
        return config.max_model_len
    output_tokens = config.output_tokens if output_tokens is None else output_tokens
    if type(max_model_len) is int and max_model_len > 0 and config.input_tokens + output_tokens > max_model_len:
        raise BenchmarkError(
            f"input_tokens ({config.input_tokens}) + output_tokens ({output_tokens}) exceeds "
            f"model max_model_len ({max_model_len}); reduce the workload length."
        )


def verify_cached(result, input_tokens, block_size, extra_recompute_blocks=0):
    if result["status"] != "ok":
        raise BenchmarkError("prefix request failed: " + str(result["error"]))
    cached = result.get("cached_tokens")
    if type(cached) is not int:
        raise BenchmarkError("prefix verification needs integer cached_tokens; enable --enable-prompt-tokens-details")
    # The final prompt token must be recomputed; cache hits end on block boundaries.
    full_prefix = (input_tokens - 1) // block_size * block_size
    threshold = max(1, full_prefix - extra_recompute_blocks * block_size)
    if cached < threshold:
        raise BenchmarkError(
            f"prefix verification needs cached_tokens>={threshold}; received {cached!r}. "
            "Check warmed prefix residency and --cache-block-size."
        )
    return max(0, (full_prefix - cached + block_size - 1) // block_size)


def prefix_probe(config, http, source, block_size, results):
    length = min(config.input_tokens, max(4096, 3 * block_size))
    if length <= 2 * block_size:
        raise BenchmarkError("prefix capability probe needs input longer than two cache blocks to verify MTP replay")
    extra_recompute_blocks = []
    for rank in range(config.data_parallel_size):
        print(f"Checking native prefix-cache replay on DP{rank}...", flush=True)
        prompt = source.build(2**32 - 1 - rank, length, synthetic=True)
        pair = [
            http.complete(prompt, 1, f"probe-{uuid.uuid4().hex}-{phase}", rank, request_phase="warmup")
            for phase in range(2)
        ]
        results.extend(pair)
        if pair[0]["status"] != "ok":
            raise BenchmarkError("prefix capability warmup failed: " + str(pair[0]["error"]))
        # MTP may drop one additional tail block. Calibrate once per DP over HTTP;
        # measured requests must then meet this same bound, even if caches evict.
        extra = verify_cached(pair[1], length, block_size, extra_recompute_blocks=1)
        extra_recompute_blocks.append(extra)
        print(f"DP{rank}: cached_tokens={pair[1]['cached_tokens']}; extra replay blocks={extra}", flush=True)
    return extra_recompute_blocks


def warm_prefixes(config, http, source, batch, warmed, reporter):
    jobs = []
    for rank in range(config.data_parallel_size):
        for index in range(batch):
            variant = source.variant(rank, index)
            key = (rank, variant)
            if key not in warmed:
                jobs.append((rank, variant))
                warmed.add(key)
    started = time.perf_counter_ns()
    results = []
    report = {"batch": batch, "duration_ms": None, "requests": results}
    reporter.report.setdefault("prefix_warmups", []).append(report)
    reporter.display(f"Warming BS/DP={batch}: {len(jobs)} new prefixes")
    reporter.save()
    # Keep one in-flight request per DP; a completed DP advances independently.
    queues = {
        rank: iter([variant for owner, variant in jobs if owner == rank]) for rank in range(config.data_parallel_size)
    }
    with futures.ThreadPoolExecutor(max_workers=config.data_parallel_size) as pool:
        pending = {}

        def submit_next(rank):
            variant = next(queues[rank], None)
            if variant is not None:
                future = pool.submit(
                    http.complete, source.build(variant), 1, f"warm-{uuid.uuid4().hex}", rank, request_phase="warmup"
                )
                pending[future] = rank

        for rank in queues:
            submit_next(rank)
        while pending:
            done, _ = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
            for future in done:
                rank = pending.pop(future)
                result = future.result()
                results.append(result)
                if result["status"] == "ok":
                    submit_next(rank)
                report["duration_ms"] = (time.perf_counter_ns() - started) / 1e6
                reporter.display(f"Warming BS/DP={batch}: completed {len(results)}/{len(jobs)} prefixes")
                reporter.save()
                if result["status"] != "ok":
                    raise BenchmarkError("prefix warmup failed: " + str(result["error"]))
    report["duration_ms"] = (time.perf_counter_ns() - started) / 1e6
    return report


class ProfileCoordinator:
    """Native HTTP profiler controls, with a client-observed token budget."""

    def __init__(self, http, mode, tokens=0, request_ids=()):
        self.http, self.mode, self.tokens = http, mode, tokens
        self.counts = dict.fromkeys(request_ids, 0)
        self.condition = threading.Condition()
        self.done, self.finished, self.thread = set(), False, None
        self.started = False
        self.result = {
            "mode": mode,
            "status": "error",
            "requested_tokens_per_request": tokens,
            "warning": "Separate profile wave; HTTP ACKs do not verify trace files or device steps.",
        }

    def control(self, action):
        with self.http.request(f"/{action}_profile", {}, timeout=PROFILE_TIMEOUT) as response:
            response.read()
            self.result[action + "_ack"] = {"http_status": response.status, "time_ns": time.perf_counter_ns()}

    def start(self):
        self.started = True  # Stop even after a partial/failed start request.
        self.control("start")

    def observe(self, request_id, count):
        with self.condition:
            if count is None:
                self.done.add(request_id)
            else:
                self.counts[request_id] += count
            if self.thread is None and not self.done and all(v >= PROFILE_WARMUP_TOKENS for v in self.counts.values()):
                self.thread = threading.Thread(target=self.capture, name="benchmark-profile")
                self.thread.start()
            self.condition.notify_all()

    def capture(self):
        try:
            self.start()
            with self.condition:
                baseline = self.counts.copy()
                self.result["start_token_counts"] = baseline
                self.condition.notify_all()

                def reached():
                    return all(self.counts[k] - v >= self.tokens for k, v in baseline.items())

                self.condition.wait_for(lambda: self.done or self.finished or reached())
                self.result["observed_tokens_per_request"] = {k: self.counts[k] - v for k, v in baseline.items()}
                self.result["status"] = "ok" if reached() else "error"
                self.result["stop_reason"] = "token_budget" if reached() else "request_finished"
                if not reached():
                    self.result["error"] = "a request ended before every stream reached the profile token budget"
        except Exception as exc:
            self.result["error"] = str(exc)
        finally:
            self.stop()

    def stop(self):
        if self.started:
            self.started = False
            try:
                self.control("stop")
            except Exception as exc:
                self.result["status"] = "error"
                self.result["stop_error"] = str(exc)

    def finish(self):
        with self.condition:
            self.finished = True
            self.condition.notify_all()
        if self.thread:
            self.thread.join()
        elif self.mode == "decode":
            self.result["error"] = "not every request reached the decode warmup before a request ended"
        self.stop()
        return self.result


def run_level(
    config,
    http,
    source,
    batch,
    reporter,
    *,
    profile_tokens=None,
    prefix_extra_recompute_blocks=None,
    request_phase=None,
    plan=None,
):
    """One synchronized wave; profiling waves are stored outside baseline results."""
    run_id = uuid.uuid4().hex
    rank_counts = None
    if plan is None:
        jobs = [
            (f"bench-{run_id}-dp{rank}-r{index}", rank, source.build(source.variant(rank, index)),
             config.output_tokens, None)
            for rank in range(config.data_parallel_size)
            for index in range(batch)
        ]
    else:
        jobs = [
            (f"bench-{run_id}-{index}", rank, prompt, output, salt)
            for index, (rank, prompt, output, salt) in enumerate(plan)
        ]
        rank_counts = Counter(job[1] for job in jobs)
    decode_slots = {job[0]: index % batch for index, job in enumerate(jobs)} if config.sync_decode_batch else None
    barrier = threading.Barrier(len(jobs) + 1)
    profile = ProfileCoordinator(http, "decode", profile_tokens, [job[0] for job in jobs]) if profile_tokens else None
    request_phase = "profile" if profile else config.request_phase if request_phase is None else request_phase
    if request_phase not in ("measure", "warmup", "profile"):
        raise BenchmarkError("request_phase must be measure, warmup or profile")
    collect_hot_kv = config.sync_decode_batch and config.hot_kv_stats and request_phase == "measure"
    row = {
        "batch": batch,
        "concurrency": len(jobs),
        "routing": "proxy_requested_dp_rank"
        if config.sync_decode_batch
        else "proxy_balanced"
        if config.pd_proxy
        else "dp_header",
        "run_id": run_id,
        "request_phase": request_phase,
        "sync_decode_batch": config.sync_decode_batch,
        "requests": [],
        "scheduler": [],
        "errors": [],
        "status": "running",
    }
    if rank_counts is not None:
        row["planned_requests_per_dp"] = [rank_counts[rank] for rank in range(config.data_parallel_size)]
    group = "profiles" if profile else "request_warmups" if request_phase == "warmup" else "levels"
    reporter.report.setdefault(group, []).append(row)
    progress_lock = threading.Lock()
    counts, completed = dict.fromkeys((job[0] for job in jobs), 0), set()

    def observe(request_id, count):
        with progress_lock:
            if count is None:
                completed.add(request_id)
            else:
                counts[request_id] += count
        if profile:
            profile.observe(request_id, count)

    def invoke(request_id, rank, prompt, output, salt):
        barrier.wait(timeout=CONTROL_TIMEOUT)
        result = http.complete(
            prompt,
            output,
            request_id,
            rank,
            observer=observe,
            request_phase=request_phase,
            decode_batch=dict(
                group=run_id,
                dp_size=config.data_parallel_size,
                batch_size=batch,
                rank=rank,
                index=decode_slots[request_id],
                phase=request_phase,
                **({"hot_kv_stats": True} if collect_hot_kv else {}),
            )
            if decode_slots is not None
            else None,
            **({"cache_salt": salt} if salt is not None else {}),
        )
        if plan is not None:
            result["planned_dp_rank"] = rank
            result["target_output_tokens"] = output
            if result["status"] == "ok" and result["prompt_tokens"] != len(prompt):
                result.update(status="error", error=f"{request_id}: prompt usage differs from the workload plan")
        return result

    try:
        with futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            pending = [pool.submit(invoke, *job) for job in jobs]
            barrier.wait(timeout=CONTROL_TIMEOUT)
            while not all(future.done() for future in pending):
                with progress_lock:
                    row["progress"] = {
                        "output_tokens": sum(counts.values()),
                        "first_token_requests": sum(v > 0 for v in counts.values()),
                        "completed_requests": len(completed),
                        "total_requests": len(jobs),
                    }
                row["scheduler"].append({"time_ns": time.perf_counter_ns(), **scheduler_metrics(http)})
                row["requests"] = [future.result() for future in pending if future.done()]
                workload = (
                    f"concurrency={len(jobs)}" if config.pd_proxy or plan is not None else f"BS/DP={batch}"
                )
                action = "Profiling" if profile else "Warmup" if request_phase == "warmup" else "Measuring"
                reporter.display(f"{action} {workload}: {row['progress']}")
                reporter.save()
                futures.wait(pending, timeout=REFRESH_SECONDS, return_when=futures.ALL_COMPLETED)
            row["requests"] = [future.result() for future in pending]
    except BaseException as exc:
        row["errors"].append(str(exc) or type(exc).__name__)
        row["status"] = "error"
        raise
    finally:
        if profile:
            row["profile"] = profile.finish()
            if row["profile"]["status"] != "ok":
                row["errors"].append(row["profile"].get("error") or row["profile"].get("stop_error"))
        reporter.save()
    row["http"] = summarize_http(row["requests"])
    row["errors"].extend(r["error"] for r in row["requests"] if r["status"] != "ok")
    if config.sync_decode_batch:
        sync = read_first_decode_step(
            http, run_id, batch, config.data_parallel_size, not row["errors"], hot_kv_stats=collect_hot_kv
        )
        if collect_hot_kv:
            row["hot_kv_hit_pct"] = summarize_hot_kv(sync.pop("hot_kv", {}), config.data_parallel_size)
        row["decode_batch_result"] = sync
        if sync["verification"] != "matched":
            row["errors"].append(
                "D first Decode step did not verify the target batch: " + (sync.get("failure") or sync["verification"])
            )
    if config.prefix_warmup and request_phase != "warmup":
        for job, result in zip(jobs, row["requests"], strict=True):
            try:
                if plan is None:
                    extra = prefix_extra_recompute_blocks[result["dp_rank"]] if prefix_extra_recompute_blocks else 0
                    verify_cached(result, config.input_tokens, config.cache_block_size, extra)
                elif result["status"] == "ok":
                    cached = result.get("cached_tokens")
                    if type(cached) is not int or len(job[2]) - cached > config.max_uncached_tokens:
                        raise BenchmarkError(
                            f"{job[0]}: cached_tokens={cached!r}; "
                            f"expected at most {config.max_uncached_tokens} uncached tokens"
                        )
            except BenchmarkError as exc:
                row["errors"].append(str(exc))
    if not profile and request_phase == "measure":
        row["overlap"] = summarize_overlap(
            row["requests"], batch, config.data_parallel_size, dp_routing=not config.pd_proxy, rank_counts=rank_counts
        )
        if row["overlap"]["status"] != "ready":
            row["errors"].append("client full-batch window unavailable: " + str(row["overlap"].get("reason")))
    row["status"] = "error" if row["errors"] else "ok"
    if group == "levels":
        reporter.report["decode_tps_by_level"] = summarize_decode_tps(reporter.report["levels"])
    reporter.save()
    reporter.display()
    return row


def run_prefill_profile(config, http, source, reporter):
    profile = ProfileCoordinator(http, "prefill")
    row = {"mode": "prefill", "status": "error"}
    reporter.report["profiles"].append(row)
    try:
        profile.start()
        variant = int(uuid.uuid4().hex[:8], 16)
        row["request"] = http.complete(
            source.build(variant), 1, f"prefill-{uuid.uuid4().hex}", 0, request_phase="profile"
        )
        profile.result["status"] = row["request"]["status"]
        if row["request"].get("error"):
            profile.result["error"] = row["request"]["error"]
        row["prefix_note"] = "Cached prefixes may reduce prefill work; cached_tokens is recorded in the response."
    except Exception as exc:
        profile.result["error"] = str(exc)
    finally:
        row["profile"] = profile.finish()
        row["status"] = row["profile"]["status"]
        reporter.save()
    return row


def varlen_plan(config, limit):
    settings = {
        "version": 1,
        "model": config.model,
        "dp": config.data_parallel_size,
        "tp": config.tensor_parallel_size,
        "rank_token_budget": config.rank_token_budget,
        "input_range": [config.min_input_tokens, config.max_input_tokens],
        "output_range": [config.min_output_tokens, config.max_output_tokens],
    }

    if config.rank_max_requests:
        settings["rank_max_requests"] = config.rank_max_requests

    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))

    def digest(header, rows):
        checksum = hashlib.sha256()
        for record in (header, *rows):
            checksum.update(encode(record).encode())
            checksum.update(b"\n")
        return checksum.hexdigest()

    used = [0] * config.data_parallel_size
    counts = [0] * config.data_parallel_size
    if config.replay_plan:
        with Path(config.replay_plan).open(encoding="utf-8") as source:
            header = json.loads(next(source))
            rows = [json.loads(line) for line in source if line.strip()]
        expected = header.pop("plan_hash")
        if expected != digest(header, rows) or any(header.get(k) != v for k, v in settings.items()):
            raise BenchmarkError("replay plan hash or workload settings do not match")
    else:
        rows = []
        with Path(config.prompt_jsonl).open("rb") as source:
            offsets = []
            while line := source.readline():
                if line.strip():
                    offsets.append(source.tell() - len(line))
            random.Random(config.dataset_seed).shuffle(offsets)
            for offset in offsets:
                source.seek(offset)
                sample = json.loads(source.readline())
                sample_id = sample.get("sample_id", f"offset-{offset}")
                prompt = sample.get("prompt_token_ids", sample.get("question"))
                if not isinstance(prompt, list) or not isinstance(sample_id, str) or not sample_id:
                    raise BenchmarkError("varlen JSONL requires a sample ID and integer token arrays")
                output = random.Random(f"{config.dataset_seed}:output:{sample_id}").randint(*settings["output_range"])
                cost = len(prompt) + output
                if not config.min_input_tokens <= len(prompt) <= config.max_input_tokens or cost > limit:
                    continue
                eligible = (
                    rank
                    for rank in range(len(used))
                    if not config.rank_max_requests or counts[rank] < config.rank_max_requests
                )
                rank = min(eligible, key=used.__getitem__, default=None)
                if rank is None or used[rank] + cost > config.rank_token_budget:
                    break
                rows.append(dict(sample_id=sample_id, prompt_token_ids=prompt, output_tokens=output, target_rank=rank))
                used[rank] += cost
                counts[rank] += 1
        header = {**settings, "dataset_seed": config.dataset_seed}
    if not rows:
        raise BenchmarkError("no variable-length requests fit the input limits and per-DP budget")
    used = [0] * config.data_parallel_size
    seen = set()
    counts = [0] * config.data_parallel_size
    for row in rows:
        sid, rank, prompt, output = (
            row[key] for key in ("sample_id", "target_rank", "prompt_token_ids", "output_tokens")
        )
        if (
            not isinstance(sid, str)
            or not sid
            or sid in seen
            or type(rank) is not int
            or not 0 <= rank < len(used)
            or not isinstance(prompt, list)
            or any(type(token) is not int or token < 0 for token in prompt)
            or not config.min_input_tokens <= len(prompt) <= config.max_input_tokens
            or type(output) is not int
            or not config.min_output_tokens <= output <= config.max_output_tokens
            or len(prompt) + output > limit
        ):
            raise BenchmarkError("invalid variable-length plan row")
        seen.add(sid)
        used[rank] += len(prompt) + output
        counts[rank] += 1
        if config.rank_max_requests and counts[rank] > config.rank_max_requests:
            raise BenchmarkError(f"variable-length plan exceeds request limit on Rank {rank}")
        if used[rank] > config.rank_token_budget:
            raise BenchmarkError(f"variable-length plan exceeds budget on Rank {rank}")
    return {**header, "plan_hash": digest(header, rows)}, rows, used


def run_varlen(config, http, reporter, limit, *, profile_tokens=None):
    header, rows, used = varlen_plan(config, limit)
    if profile_tokens and min(row["output_tokens"] for row in rows) <= PROFILE_WARMUP_TOKENS + profile_tokens:
        raise BenchmarkError("every plan request needs output_tokens > warmup_tokens + profile_decode_tokens")
    plan_path = reporter.directory / "plan.jsonl"
    with plan_path.open("w", encoding="utf-8") as dest:
        for row in (header, *rows):
            dest.write(json.dumps(row, separators=(",", ":")) + "\n")
    run_id = uuid.uuid4().hex
    jobs = [
        (row["target_rank"], row["prompt_token_ids"], row["output_tokens"], f"{run_id}-{i}")
        for i, row in enumerate(rows)
    ]
    by_rank = [[] for _ in used]
    for job in jobs:
        by_rank[job[0]].append(job)
    reporter.report["varlen"] = {
        "plan_hash": header["plan_hash"],
        "plan_file": str(plan_path),
        "input_tokens": distribution([len(job[1]) for job in jobs]),
        "target_output_tokens": distribution([job[2] for job in jobs]),
        "ranks": [
            {
                "rank": rank,
                "reserved_tokens": used[rank],
                "requests": len(queue),
                "input_tokens": distribution([len(job[1]) for job in queue]),
            }
            for rank, queue in enumerate(by_rank)
        ],
    }
    reporter.display(f"Plan: {plan_path}; requests/DP={[len(queue) for queue in by_rank]}")
    reporter.save()

    if config.prefix_warmup and config.request_phase == "measure":
        def warm(queue):
            for rank, prompt, _, salt in queue:
                result = http.complete(prompt, 1, f"warm-{salt}", rank, request_phase="warmup", cache_salt=salt)
                if result["status"] != "ok":
                    raise BenchmarkError(f"variable-length warmup failed for planned Rank {rank}: {result['error']}")

        with futures.ThreadPoolExecutor(max_workers=len(by_rank)) as pool:
            list(pool.map(warm, by_rank))

    for _ in range(config.warmup_rounds):
        # Warm the service without populating the measured requests' cache salts.
        warmup_id = uuid.uuid4().hex
        warmup_jobs = [(rank, prompt, output, f"{warmup_id}-{i}") for i, (rank, prompt, output, _) in enumerate(jobs)]
        row = run_level(config, http, None, "varlen", reporter, request_phase="warmup", plan=warmup_jobs)
        if row["status"] != "ok":
            raise BenchmarkError("request warmup failed: " + str(row["errors"]))
    for _ in range(config.measure_rounds):
        if not config.prefix_warmup:
            run_id = uuid.uuid4().hex
            jobs = [(rank, prompt, output, f"{run_id}-{i}") for i, (rank, prompt, output, _) in enumerate(jobs)]
        row = run_level(config, http, None, "varlen", reporter, plan=jobs)
    if profile_tokens and row["status"] == "ok":
        run_level(config, http, None, "varlen", reporter, plan=jobs, profile_tokens=profile_tokens)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in dataclasses.fields(Config):
        options = {"default": field.default}
        if isinstance(field.default, bool):
            options["action"] = argparse.BooleanOptionalAction
        elif field.name == "levels":
            options.update(
                type=lambda text: tuple(map(int, text.split(","))),
                help="nominal batch sizes per DP; proxy concurrency=level*DP: 1,2,4,8,16",
            )
        else:
            options["type"] = type(field.default)
        if field.name in (
            "levels",
            "data_parallel_size",
            "tensor_parallel_size",
            "request_timeout",
            "sync_decode_batch",
        ):
            options["default"] = None
        if field.name == "hot_kv_stats":
            options["help"] = "collect Hot KV hit-rate stats on synchronized PD measurement waves"
        if field.name == "measure_rounds":
            options["help"] = "number of independent measurement waves per level (default: 1)"
        if field.name == "sync_decode_batch":
            options["help"] = "optional assertion of the Proxy setting; defaults to automatic discovery"
        if field.name == "dataset_length_policy":
            options["choices"] = ("truncate", "strict")
        if field.name == "request_phase":
            options["choices"] = ("measure", "warmup")
        if field.name == "prefix_warmup":
            options.update(default=None, help="APC verification (default: on for direct vLLM, off for PD Proxy)")
        if field.name == "pd_proxy":
            options["help"] = "send inference through PD Proxy; routing and per-card batch are backend controlled"
        if field.name == "metadata_base_url":
            options["help"] = "P/D backend origin used only for model validation and tokenization in PD Proxy mode"
        if field.name == "ignore_env_proxy":
            options["help"] = "bypass environment HTTP(S) proxies for both inference and metadata requests"
        if field.name == "result_dir":
            options["help"] = (
                "overwrite live.json/result.json in this directory for each run; use another path to archive"
            )
        parser.add_argument("--" + field.name.replace("_", "-"), **options)
    profile_group = parser.add_mutually_exclusive_group()
    profile_group.add_argument("--profile-prefill", action="store_true")
    profile_group.add_argument("--profile-decode", action="store_true")
    parser.add_argument("--profile-decode-batch", type=int)
    parser.add_argument("--profile-decode-tokens", type=int, default=8)
    args = parser.parse_args(argv)
    if args.prefix_warmup is None:
        args.prefix_warmup = Config.prefix_warmup and not args.pd_proxy
    config = Config(
        **{
            field.name: field.default if getattr(args, field.name) is None else getattr(args, field.name)
            for field in dataclasses.fields(Config)
        }
    )
    validate_config(config)
    if config.pd_proxy and (args.profile_prefill or args.profile_decode):
        raise BenchmarkError("PD Proxy does not expose /start_profile or /stop_profile; profile a backend directly")
    if config.varlen and (args.profile_prefill or args.profile_decode_batch is not None):
        raise BenchmarkError("--varlen supports Decode profiling with the full workload plan")
    if args.profile_decode_batch is not None and not args.profile_decode:
        raise BenchmarkError("--profile-decode-batch requires --profile-decode")
    if args.profile_decode_batch is not None and args.profile_decode_batch not in config.levels:
        raise BenchmarkError("--profile-decode-batch must be included in --levels")
    if args.profile_decode_tokens <= 0:
        raise BenchmarkError("profile token budget must be positive")
    if (
        args.profile_decode
        and not config.varlen
        and config.output_tokens <= PROFILE_WARMUP_TOKENS + args.profile_decode_tokens
    ):
        raise BenchmarkError("decode profiling needs output_tokens > warmup_tokens + profile_tokens")
    return config, args


def main(argv=None):
    reporter = None
    try:
        config, args = parse_args(argv)
        reporter = Reporter(config)
        http = Http(config)
        if config.pd_proxy:
            discover_decode_batch(http, config, args)
            if not config.metadata_base_url:
                raise BenchmarkError("--pd-proxy requires --metadata-base-url unless Proxy discovers the D endpoint")
            validate_config(config)
            reporter.report["config"].update(
                metadata_base_url=config.metadata_base_url,
                data_parallel_size=config.data_parallel_size,
                tensor_parallel_size=config.tensor_parallel_size,
                levels=config.levels,
                request_timeout=config.request_timeout,
                sync_decode_batch=config.sync_decode_batch,
            )
        workload = "variable-length" if config.varlen else f"input={config.input_tokens}; output={config.output_tokens}"
        print(
            f"Endpoint={config.base_url}; model={config.model}; {workload}; DP={config.data_parallel_size}; "
            f"TP={config.tensor_parallel_size} (metadata)",
            flush=True,
        )
        metadata_http = http
        if config.pd_proxy:
            metadata_http = Http(dataclasses.replace(config, base_url=config.metadata_base_url, pd_proxy=False))
            if config.varlen:
                print(f"PD Proxy mode: metadata={config.metadata_base_url}; ordinary routing; concurrency from plan.")
            else:
                print(
                    f"PD Proxy mode: metadata={config.metadata_base_url}; concurrency=level*DP; "
                    "APC probing and profiling disabled."
                )
        limit = preflight(metadata_http, config, output_tokens=1 if args.profile_prefill else config.output_tokens)
        if config.sync_decode_batch:
            print("Synchronized Decode: wait for all D ranks' KV-ready requests and verify the first Decode step.")
        if config.varlen:
            reporter.report["input_source"] = "varlen replay plan" if config.replay_plan else "varlen JSONL"
            source = None
        else:
            source = PromptSource(config, metadata_http)
            reporter.report["input_source"] = (
                "JSONL first record" if source.dataset is not None else "synthetic token IDs"
            )
        print("Decode TPS: client token arrivals in (latest first, earliest last]. Avg is per DP.")
        print(
            f"Request phase={config.request_phase}; request warmup rounds={config.warmup_rounds}, "
            f"warmup BS/DP={config.warmup_batch_size}; only measure requests belong to baseline levels."
        )
        if config.varlen:
            profile_tokens = args.profile_decode_tokens if args.profile_decode else None
            run_varlen(config, http, reporter, limit, profile_tokens=profile_tokens)
        elif args.profile_prefill:
            run_prefill_profile(config, http, source, reporter)
        else:
            warmed = set()
            prefix_extra_recompute_blocks = None
            if config.prefix_warmup:
                reporter.report["prefix_probe"] = []
                prefix_extra_recompute_blocks = prefix_probe(
                    config, http, source, config.cache_block_size, reporter.report["prefix_probe"]
                )
                reporter.report["prefix_extra_recompute_blocks"] = prefix_extra_recompute_blocks
            for _ in range(config.warmup_rounds):
                row = run_level(config, http, source, config.warmup_batch_size, reporter, request_phase="warmup")
                if row["status"] != "ok":
                    raise BenchmarkError("request warmup failed: " + str(row["errors"]))
            for batch in config.levels:
                if config.prefix_warmup:
                    warm_prefixes(config, http, source, batch, warmed, reporter)
                for _ in range(config.measure_rounds):
                    run_level(
                        config,
                        http,
                        source,
                        batch,
                        reporter,
                        prefix_extra_recompute_blocks=prefix_extra_recompute_blocks,
                    )
                if args.profile_decode and args.profile_decode_batch in (None, batch):
                    run_level(
                        config,
                        http,
                        source,
                        batch,
                        reporter,
                        profile_tokens=args.profile_decode_tokens,
                        prefix_extra_recompute_blocks=prefix_extra_recompute_blocks,
                    )
        failed = any(
            row["status"] != "ok"
            for row in reporter.report["levels"]
            + reporter.report["profiles"]
            + reporter.report.get("request_warmups", [])
        )
        reporter.report["status"] = "error" if failed else "ok"
        return 1 if failed else 0
    except (Exception, KeyboardInterrupt) as exc:
        if reporter:
            reporter.report["status"] = "error"
            reporter.report["error"] = str(exc) or type(exc).__name__
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if reporter:
            try:
                reporter.save(final=True)
                print(f"Results: {reporter.directory / 'result.json'}")
            finally:
                reporter.close()


if __name__ == "__main__":
    raise SystemExit(main())
