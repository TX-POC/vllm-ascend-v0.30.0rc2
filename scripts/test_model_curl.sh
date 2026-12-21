#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: bash scripts/test_model_curl.sh [both|short|long] [--level N] [--data-parallel-size DP] [--check-code]
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON_BIN:-python3}" - "$script_dir" "$@" <<'PY'
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

parser = argparse.ArgumentParser(prog="test_model_curl.sh")
parser.add_argument("mode", nargs="?", choices=["both", "short", "long"], default="both")
parser.add_argument("--level", type=int, default=1, help="concurrent requests per targeted rank, or total without DP routing")
parser.add_argument("--data-parallel-size", type=int, help="route one wave across these DP ranks")
parser.add_argument("--check-code", action="store_true", help="ask each request to reproduce its own unique code")
args = parser.parse_args(sys.argv[2:])
if args.level < 1 or (args.data_parallel_size is not None and args.data_parallel_size < 1):
    parser.error("level and data-parallel-size must be positive")
total = args.level * (args.data_parallel_size or 1)
prompts = json.loads(Path(os.getenv("DSA_PROMPTS_FILE", Path(sys.argv[1]) / "prompts/dsa_request_prompts.json")).read_text())
output = Path(os.getenv("DSA_OUTPUT_DIR", Path.cwd() / "scripts/result" / f"curl_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"))
output.mkdir(parents=True, exist_ok=True)
endpoint = os.getenv("DSA_BASE_URL", "http://127.0.0.1:8080").rstrip("/") + "/v1/chat/completions"
headers = ["--header", "Authorization: Bearer " + os.getenv("DSA_API_KEY", "EMPTY"), "--header", "Content-Type: application/json"]
print(f"[dsa-e2e] {endpoint} level={args.level} DP={args.data_parallel_size or 'auto'} concurrency={total} output={output}", flush=True)


def send(job):
    name, request, response, route, code = job
    try:
        status = subprocess.check_output([
            "curl", "--noproxy", "*", "--connect-timeout", "10", "--silent", "--show-error",
            "--output", str(response), "--write-out", "%{http_code}", *headers, *route,
            "--data-binary", f"@{request}", endpoint,
        ], text=True)
        if not status.startswith("2"):
            return False, f"HTTP {status}"
        body = json.loads(response.read_text())
        if "error" in body:
            return False, str(body["error"])
        choice = body["choices"][0]
        message = choice["message"]
        texts = [s for k in ("reasoning", "reasoning_content", "content")
                 if isinstance((s := message.get(k)), str) and s.strip()]
        if not texts or any("\ufffd" in s for s in texts):
            return False, "empty or invalid generated text"
        reason = choice.get("finish_reason")
        answer = (message.get("content") or "").strip()
        if code and answer != code:
            return False, f"expected={code} got={answer[:100]!r} finish={reason}"
        if total == 1:
            print(f"[dsa-e2e] {name} response:", *texts, sep="\n")
            print("usage:", json.dumps(body.get("usage", {}), ensure_ascii=False))
            print("finish_reason:", reason)
            if reason == "length":
                print("NOTE: output reached max_tokens; increase DSA_MAX_TOKENS if the answer is unfinished.")
        return True, f"finish={reason} {(answer or texts[-1])[:100]!r}"
    except subprocess.CalledProcessError as exc:
        return False, f"curl exit={exc.returncode}"
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        return False, str(exc)


failed = 0
for case in (["short", "long"] if args.mode == "both" else [args.mode]):
    prompt = prompts.get(case + "_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        parser.error(f"{case}_prompt must be a non-empty string")
    if case == "short" and prompt not in (prompts.get("long_prompt") or ""):
        parser.error("short_prompt must be extracted from long_prompt")
    jobs = []
    for i in range(total):
        name = case if total == 1 else f"{case}_{i:04d}"
        route = ["--header", f"X-data-parallel-rank: {i % args.data_parallel_size}"] if args.data_parallel_size else []
        code = f"{(731927 + i * 10103) % 1000000:06d}" if args.check_code else None
        text = f"本次请求的验证码是{code}。\n{prompt}\n请只输出开头的六位验证码，不要输出其他文字。" if code else prompt
        request = output / f"{name}_request.json"
        body = {"model": os.getenv("DSA_MODEL", "glm"), "messages": [{"role": "user", "content": text}],
                "temperature": 0, "max_tokens": int(os.getenv("DSA_MAX_TOKENS", "512")), "stream": False}
        request.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        jobs.append((name, request, output / f"{name}_response.json", route, code))
    passed = 0
    with ThreadPoolExecutor(max_workers=total) as pool:
        for job, (ok, detail) in zip(jobs, pool.map(send, jobs)):
            passed += ok
            print(f"{job[0]} {'PASS' if ok else 'FAIL'} {detail}", flush=True)
    print(f"[dsa-e2e] {case} {'code' if args.check_code else 'HTTP/text'} PASS {passed}/{total}")
    failed += total - passed
sys.exit(int(failed != 0))
PY
