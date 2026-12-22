# SPDX-License-Identifier: Apache-2.0
"""Execute the service prepare method without loading the NPU/vLLM runtime."""

import ast
import sys
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]


def prepare_method(name="prepare"):
    path = ROOT / "vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DecodeHotCache")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = dict(torch=torch, np=np, TOPK=2048, MAX_QUERIES=4, BLOCK_SIZE=128, TAIL=384, NATIVE_BITMAP_WORDS=512)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def policy(fused):
    inputs = {
        name: torch.empty(3, dtype=torch.int32)
        for name in ("entries", "query_ends", "budgets", "lengths", "logical", "miss_counts")
    }
    inputs["blocks"] = torch.zeros(2, 3, 35, dtype=torch.int32)
    cache = SimpleNamespace(
        pool=SimpleNamespace(
            on_npu=False,
            max_requests=3,
            max_tokens=4096,
            storage={"token_to_slot": torch.empty(0), "slot_to_token": torch.empty(0)},
        ),
        turn=0,
        done=[None, None],
        transfer_host=[{}, {}],
        max_queries=12,
        query_width=4,
        spare_slots=torch.zeros(2, 3, 2048, dtype=torch.int32),
        spare_bitmap=torch.zeros(2, 3, 512, dtype=torch.int32),
        abc_descriptors=torch.zeros(2, 3, 4, dtype=torch.int32),
        fused_candidate_bitmap=torch.zeros((2, 3, 128), dtype=torch.int32) if fused else None,
        owners={"a": 1, "b": 2},
        map_groups=[0, 1],
        abc_begin={(req, group): 4096 for req in ("a", "b") for group in range(2)},
        abc_rows={0: 0, 1: 1},
        abc_runs=((None, 4096),),
        owner_bitmaps=None,
        layered_hot=False,
        decode_metadata=None,
        replay_pending=set(),
        uploaded_budgets=None,
        history_capacity=4096,
        slot_capacity=4480,
        tail_start=4096,
        tail_tokens=384,
        _join_prefetch=lambda: None,
        _hbm_binding=lambda _: None,
        _hbm_table=lambda req: [1 if req == "a" else 2],
        plan_members={0: (0,), 1: (1,)},
        plan_owners=(0, 1),
        plan_layers=(0, 1),
        plan_rows={0: 0, 1: 1},
        inputs=inputs,
        write_slots=torch.empty(12, dtype=torch.int64),
        query_bases=torch.empty(12, 1, 1, dtype=torch.int64),
        cursors=torch.zeros(2),
        uploaded_table_owners=(1, 2),
        resident_tables=torch.zeros(3, 35, dtype=torch.int32),
    )
    cache._validate_shared_progress = prepare_method("_validate_shared_progress").__get__(cache)
    return cache


def manager(ids, shift=0):
    frames = []
    for group in range(2):
        rows = []
        for req in ids:
            candidates = (np.arange(2048, dtype=np.int32) + group * 777 + (req == "b") * 311 + shift) % 4096
            state = SimpleNamespace(
                addresses=list(range(32)), progress=SimpleNamespace(computed_tokens=4096, write_end=4097)
            )
            bitmap = np.zeros(512, np.uint32)
            np.bitwise_or.at(bitmap, candidates // 32, np.left_shift(np.uint32(1), candidates % 32).astype(np.uint32))
            rows.append(
                SimpleNamespace(state=state, lru=SimpleNamespace(hot_snapshot=(candidates, bitmap.view(np.int32))))
            )
        frames.append(SimpleNamespace(device=None, request_ids=ids, rows=rows, query_offsets=np.arange(len(ids) + 1)))
    return SimpleNamespace(groups=frames)


def test_group_mapping_reorder_shrink_and_native_unchanged():
    prepare = prepare_method()
    fused, native = policy(True), policy(False)
    abc = SimpleNamespace(update_abc=Mock())
    with patch.dict(sys.modules, {"kvip.cache.abc": abc}):
        for ids, shift in ((["a", "b"], 0), (["b", "a"], 109), (["b"], 509)):
            frame = manager(ids, shift)
            for instance in (fused, native):
                prepare(instance, frame, decode=True, padded_requests=3)
            for group in range(2):
                expected = torch.zeros((3, 4096), dtype=torch.int64)
                for row in range(len(ids)):
                    slots = torch.from_numpy(frame.groups[group].rows[row].lru.hot_snapshot[0]).long()
                    expected[row, slots] = 1
                words = (expected.view(3, -1, 32) << torch.arange(32)).sum(dim=-1).to(torch.int32)
                assert torch.equal(fused.fused_candidate_bitmap[group], words)
            assert not torch.count_nonzero(fused.spare_bitmap)
            assert all(host["bitmap_batch"].shape[-1] == 128 for host in fused.transfer_host if host)
            for name in ("spare_slots", "abc_descriptors", "write_slots", "query_bases"):
                assert torch.equal(getattr(fused, name), getattr(native, name))
            for name in native.inputs:
                assert torch.equal(fused.inputs[name], native.inputs[name])
            assert all("reserved_hot_batch" not in host for host in native.transfer_host)
    assert abc.update_abc.call_count == 6


def test_fused_staging_consumes_compact_bitmap_when_committed():
    prepare = prepare_method()
    fused = policy(True)
    frame = manager(["a", "b"])
    frame.lru_upload = SimpleNamespace(
        copy_to=Mock(), missing_rows=Mock(return_value=[]), row_order=torch.empty(3, dtype=torch.int64)
    )
    with patch.dict(sys.modules, {"kvip.cache.abc": SimpleNamespace(update_abc=Mock())}):
        prepare(fused, frame, decode=True, padded_requests=3)
    requests, slots, bitmap, _, seed = frame.lru_upload.copy_to.call_args.args
    assert requests == (("a", 1), ("b", 2))
    assert seed is None
    assert slots.data_ptr() == fused.spare_slots.data_ptr()
    assert bitmap is fused.fused_candidate_bitmap
    assert "bitmap_batch" not in fused.transfer_host[0]


def test_short_service_prepare_keeps_original_lru_in_every_group():
    prepare = prepare_method()
    fused = policy(True)
    frame = manager(["b", "a"], shift=1800)
    for group in range(2):
        for row, item in enumerate(frame.groups[group].rows):
            committed = (128, 3968)[row]
            item.state.addresses = list(range(committed // 128))
            item.state.progress.computed_tokens = committed + 1
            item.state.progress.write_end = committed + 2
            fused.abc_begin[frame.groups[group].request_ids[row], group] = committed
    with patch.dict(sys.modules, {"kvip.cache.abc": SimpleNamespace(update_abc=Mock())}):
        prepare(fused, frame, decode=True, padded_requests=3)
    for group in range(2):
        for row, committed in enumerate((128, 3968)):
            slots = fused.spare_slots[group, row].long()
            original, _ = frame.groups[group].rows[row].lru.hot_snapshot
            assert torch.equal(slots, torch.from_numpy(original).long())
            if row == 0:
                assert slots[0] >= committed
            words = fused.fused_candidate_bitmap[group, row]
            assert ((words[slots // 32] >> (slots % 32)) & 1).all()
            assert fused.abc_descriptors[group, row, 1] == (2, 1)[row]


def test_service_workspace_uses_external_kvip():
    from kvip.adapters.vllm.inputs import QueryInputs
    from kvip.adapters.vllm.lifetch_v2 import V2Workspace

    path = ROOT / "vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py"
    tree = ast.parse(path.read_text())
    method = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "initialize_fused_workspace"
    )
    scope = dict(torch=torch, SimpleNamespace=SimpleNamespace, copy=copy)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    state = SimpleNamespace(
        fused_history=4096,
        fused_workspace=None,
        pool=SimpleNamespace(max_requests=3, device="cpu"),
        history_capacity=2048,
        max_history=4096,
    )
    config = SimpleNamespace(build_dir="/external/KVAF/build-npu")

    def cpu_inputs(*args, **kwargs):
        return QueryInputs(*args, **kwargs, pin_memory=False)

    with (
        patch("kvip.runtime.build.kvaf_build_paths", return_value=("/cann", "/headers")),
        patch("kvip.runtime.device.query_device_resources", return_value={"effective_aic": 32, "aiv": 64}),
        patch("kvip.adapters.vllm.lifetch_v2.QueryInputs", side_effect=cpu_inputs),
    ):
        scope["initialize_fused_workspace"](state, config, 0, "Ascend950PR_9599", index_heads=32)
    assert isinstance(state.fused_workspace, V2Workspace)
    assert state.fused_workspace.scores.shape == (2, 4, 4096)
    assert state.fused_setup.batch == 2
    # Before DDR initialization the profiler must account for KVIP's maximum Fetch workspace.
    assert state.fused_workspace.fetch.cores == 4
