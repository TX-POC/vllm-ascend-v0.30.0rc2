# SPDX-License-Identifier: Apache-2.0
"""Per-replay KV payloads and LIFetchV2 Fetch timing for TorchNPU captures."""

import ctypes
import json
import logging
import os
import time
from contextlib import contextmanager
from itertools import accumulate
from pathlib import Path
from threading import get_native_id

import numpy as np
import torch

logger = logging.getLogger("vllm")

# ScoreBindings.reservedTransport and the per-AIV record written by KVIP RunFetch.
_FETCH_POINTER = 22  # followed by PostTrace* in KVIP ScoreBindings
_COMPLETION_POINTER = 6  # FetchBindings.completion, per-lane PostWord[32]
_QUERIES = 4
_POST_WORDS = 32  # int32 words per PostTrace (128 bytes)
_COMPLETED = 5  # PostStage::Completed
_LANE_WORDS = 32  # int32 words
_CALIBRATION_TICKS = 20_000_000
_CLOCK_TOLERANCE = 0.02


def allocate_receipts(policy):
    """Keep the graph's dense status array immediately after the per-lane records."""
    owners = len(policy.plan_layers)
    cores = policy.fused_workspace.fetch.cores
    if policy.gather_workspace is not None:
        cores = max(cores, policy.gather_workspace.fetch.cores)
    batch = policy.pool.max_requests - 1
    posts = owners * batch * _QUERIES * _POST_WORDS
    words = owners * cores * _LANE_WORDS
    # Zero topkDetail in every PostTrace. Only the profiling packet copies
    # this prefix. Normal feedback still starts at fused_errors.
    packet = policy.fused_errors.new_zeros(posts + 2 * words + owners * batch)
    policy.fused_posts = packet[:posts].view(owners, batch, _QUERIES, _POST_WORDS)
    policy.fused_completions = packet[posts : posts + words].view(owners, cores, _LANE_WORDS)
    policy.fused_receipts = packet[posts + words : posts + 2 * words].view(owners, cores, _LANE_WORDS)
    policy.fused_errors = packet[posts + 2 * words :].view(owners, -1)


def _stage_times(post, first, last, mhz, bpr):
    """PostTrace[batch, Q, 16]. Report offsets from the earliest scored shard."""
    # Bypassed short/padded rows get identical synthetic begin/end clocks.
    begin, end = post[..., 7], post[..., 8]
    scored = (begin > 0) & (end > begin)
    if not scored.any():
        return None
    origin = int(begin[scored].min())
    start, topk, lidu, done = (post[..., i] for i in range(1, 5))
    if not np.all((end <= start) & (start <= topk) & (topk <= lidu) & (lidu <= done)):
        return None

    def offset(ticks):
        return round((int(ticks) - origin) / mhz, 3)

    def average(ticks):
        return round(float(ticks[scored].mean()) / mhz, 3)

    # Q0 publishes the FIFO ticket before finishing its own map updates.
    # post_last covers all Q lanes, not the publication or the CQ wait.
    rows = []
    for i in range(0, len(post), bpr):
        group = slice(i, i + bpr)
        active = scored[group]
        if active.any():
            rows.append(
                [
                    i // bpr,
                    offset(begin[group][active].min()),
                    offset(end[group][active].max()),
                    offset(done[group].max()),
                ]
            )
    result = dict(
        score_us=offset(end[scored].max()),
        post_start_us=offset(start[scored].min()),
        post_first_us=offset(done.max(axis=1)[scored.any(axis=1)].min()),
        post_last_us=offset(done.max()),
        post_lag_us=average(start - end),
        topk_us=average(topk - start),
        lidu_us=average(lidu - topk),
        post_finish_us=average(done - lidu),
        rounds=rows,
    )
    if last > first >= origin:
        result.update(fetch_start_us=offset(first), fetch_end_us=offset(last))
    return result


def _counter_mhz(selector):
    """Calibrate the same AIV counter as KVIP diagnose, outside the profiler window."""
    launch = selector.lease.library.kvip_counter_calibration
    launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    launch.restype = ctypes.c_uint32
    device = selector.bindings.device
    stream = torch.npu.current_stream(device)
    output = torch.empty(4, dtype=torch.int64, device=device)
    samples = []
    for _ in range(4):  # Drop the first launch.
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record(stream)
        # ctypes submits directly to ACL, bypassing the TorchNPU task queue.
        start.synchronize()
        if launch(output.data_ptr(), stream.npu_stream):
            raise RuntimeError("KVIP counter calibration launch failed")
        end.record(stream)
        end.synchronize()
        first, last = output.cpu().tolist()[:2]
        elapsed_us = start.elapsed_time(end) * 1000
        if last - first < _CALIBRATION_TICKS or not np.isfinite(elapsed_us) or elapsed_us <= 0:
            raise RuntimeError("Invalid KVIP counter sample")
        samples.append((last - first) / elapsed_us)
    mhz = float(np.median(samples[1:]))
    # A single descheduled host sample need not invalidate the calibration.
    if np.count_nonzero(np.isclose(samples[1:], mhz, rtol=_CLOCK_TOLERANCE)) < 2:
        raise RuntimeError("Unstable KVIP counter frequency")
    return mhz


class TrafficTrace:
    """One local profile session. Only the feedback worker reads completed DMA buffers."""

    def __init__(self, policy):
        self.policy = policy
        self.layers = list(accumulate(policy.group_sizes, initial=0))
        self.fused = bool(policy.indexer_selectors)
        self.frames = []
        self.gets = []
        self.puts = []
        self.steps = set()

    @torch.inference_mode()
    def bind(self, selectors, enabled=True):
        # Preserve every address bit. A Fill scalar may pass through float.
        policy = self.policy
        # KVIP diagnose reports Fetch errors in completion instead of trapping.
        # Give each owner its own line so later layers cannot overwrite it.
        for owner, selector in selectors.items():
            row = policy.plan_rows[owner]
            completion = policy.fused_completions[row] if enabled else selector.workspace.fetch.completion
            addresses = torch.tensor(
                [
                    policy.fused_receipts[row].data_ptr() if enabled else 0,
                    policy.fused_posts[row].data_ptr() if enabled else 0,
                    completion.data_ptr(),
                ],
                dtype=torch.int64,
                device="cpu",
                pin_memory=policy.pool.on_npu,
            )
            selector.fetch_binding[_COMPLETION_POINTER : _COMPLETION_POINTER + 1].copy_(
                addresses[2:], non_blocking=True
            )
            selector.bindings[_FETCH_POINTER : _FETCH_POINTER + 2].copy_(addresses[:2], non_blocking=True)

    @contextmanager
    def mark(self, forward, step):
        self.steps.add(step)
        with forward, torch.profiler.record_function(f"kvaf: traffic {step}"):
            yield

    def packet(self, errors):
        # Reuse the original error D2H and Event. Both views share one allocation.
        receipts = self.policy.fused_receipts
        rows = len(receipts)
        width = self.policy.fused_posts[0].numel() + 2 * receipts[0].numel() + errors.shape[1]
        return self.policy.fused_posts.as_strided((rows, width), (width, 1))

    def collect(self, step, counts, errors):
        # Called before dropping superseded LRU snapshots. Staging is recycled
        # immediately afterwards, so retain only the few populated words.
        if self.fused:
            lanes = self.policy.fused_receipts.shape[1]
            split = len(errors) * lanes * _LANE_WORDS
            raw = errors.reshape(-1)
            post_words = self.policy.fused_posts.numel()
            posts = raw[:post_words].view(np.int64).reshape(len(errors), -1, _QUERIES, _POST_WORDS // 2)
            raw = raw[post_words:]
            completion = raw[:split].reshape(len(errors), lanes, _LANE_WORDS)
            timing = raw[split : 2 * split].view(np.int64).reshape(len(errors), lanes, -1)
            errors = raw[2 * split :].reshape(len(errors), -1)
            # A smaller Gather graph leaves the other Direct receipts untouched.
            # The dense error width identifies the batch even after async D2H.
            selectors = getattr(self.policy, "fused_selectors_by_batch", {}).get(errors.shape[1])
            settings = {}
            if selectors:
                selector = next(iter(selectors.values()))
                ws = selector.workspace
                lanes = ws.fetch.cores
                settings = dict(
                    batch=errors.shape[1],
                    bpr=ws.batch_per_round,
                    post_aivs=selector.lanes,
                    fetch_aivs=lanes,
                    backend="aiv_direct" if ws.fetch_backend == "direct" else ws.fetch_backend,
                    score_aics=selector.aics - (selector.lanes + lanes + 1) // 2,
                )
                active = completion[:, :lanes]
                # RunFetch stores the timeline length in word 3, not an error.
                bad = (active[..., 0] != _COMPLETED) | (active[..., 1] != 0)
                if bad.any():
                    owner, lane = np.argwhere(bad)[0]
                    raise RuntimeError(
                        f"LIFetchV2 Fetch failed step={step} owner={owner} lane={lane} "
                        f"completion={active[owner, lane, :4].tolist()}"
                    )
            if step not in self.steps:
                return errors
            self.frames.append(
                (step, (timing[:, :lanes, :4].copy(), posts[:, : errors.shape[1], :, :9].copy(), settings))
            )
        elif counts is not None:
            self.frames.append((step, counts[:, -1].copy()))
        return errors

    def eager(self, group, start_ns, size, *, write):
        calls = self.puts if write else self.gets
        calls.append(
            dict(start_ns=start_ns, end_ns=time.time_ns(), tid=get_native_id(), layer=self.layers[group], bytes=size)
        )

    def _frames(self, mhz):
        for step, data in self.frames:
            if not self.fused:
                yield dict(step=step, tokens=data.tolist())
                continue
            receipts, posts, settings = data
            first, last, requests, valid = receipts.transpose(2, 0, 1)
            if not np.all(valid == 1) or np.any(requests < 0):
                continue
            frame = dict(step=step, tokens=requests.sum(axis=1).tolist())
            if mhz:
                # Overlapping Fetch AIVs share a wall-clock interval. Exclude idle lanes.
                active = requests > 0
                begin = np.where(active, first, np.iinfo(np.int64).max).min(axis=1)
                finish = np.where(active, last, 0).max(axis=1)
                frame["fetch_us"] = [round(int(b - a) / mhz, 6) if b > a > 0 else None for a, b in zip(begin, finish)]
                if settings:
                    frame["config"] = settings
                    frame["stages"] = [
                        _stage_times(post, a, b, mhz, settings["bpr"])
                        for post, a, b in zip(posts, begin, finish, strict=True)
                    ]
            yield frame

    def save(self, directory):
        policy = self.policy
        mhz = None
        if self.fused and self.frames:
            try:
                mhz = _counter_mhz(next(iter(policy.indexer_selectors.values())))
            except (AttributeError, RuntimeError) as error:
                logger.warning("KVAF Fetch clock unavailable, recording payload only: %s", error)
        frames = list(self._frames(mhz))
        if len(frames) != len(self.steps):
            logger.warning(
                "KVAF profile recorded %d/%d steps. Check the installed KVIP version.", len(frames), len(self.steps)
            )
        groups = policy.plan_layers
        record = dict(
            pid=os.getpid(),
            backend="li_fetch" if self.fused else "batch_get",
            owners=[[self.layers[i] for i in policy.plan_members[g]] for g in groups],
            token_bytes=[policy.writer.groups[g].geometry[0] for g in groups],
            frames=frames,
            gets=self.gets,
            puts=self.puts,
            counter_mhz=mhz,
        )
        path = Path(directory) / f"kvaf_traffic_{os.getpid()}_{time.time_ns()}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, separators=(",", ":")))
        logger.info("KVAF traffic saved %s (steps=%d puts=%d)", path, len(frames), len(self.puts))


def profile_traffic(runner, start, directory):
    state = getattr(runner, "kvaf_cache_state", None)
    policy = getattr(state, "policy", None)
    if policy is None or policy.writer is None:
        return
    if start:
        trace = TrafficTrace(policy)
        for selectors in policy.fused_selectors_by_batch.values():
            trace.bind(selectors)
        policy.traffic_trace = trace
    elif (trace := policy.traffic_trace) is not None:
        policy.traffic_trace = None
        for selectors in policy.fused_selectors_by_batch.values():
            trace.bind(selectors, False)
        if not directory:
            return
        policy.writer.feedback.wait_pending()
        try:
            trace.save(directory)
        except OSError:
            logger.exception("Could not save KVAF profiling data")
