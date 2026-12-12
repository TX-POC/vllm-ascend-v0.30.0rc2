# SPDX-License-Identifier: Apache-2.0
"""Bounded Target prefix retention, real CPU tensor copies and fake DDR transport."""

import importlib
import sys
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from . import test_adapter as helpers
from . import test_prefill as fixture
from .test_grouped_get import Runtime
from .test_packed_put import PackedBytes, packed

package = helpers.PACKAGE.__name__
directory = importlib.import_module(f"{package}.prefill_cache")
Pool = importlib.import_module(f"{package}.state").DDRSlotPool


def test_budget_units_and_validation():
    base = dict(enabled=True, build_dir="test")
    page_bytes = 78 * 128 * 656

    def parse(**values):
        return helpers.KVAFConfig.from_dict({**base, **values}).prefill_pages(page_bytes)

    assert parse() == 0
    assert parse(prefill_hbm_tokens=131072) == 1024
    assert parse(prefill_hbm_gib=3.25) == int(3.25 * (1 << 30)) // page_bytes
    for invalid in (
        dict(prefill_hbm_tokens=1),
        dict(prefill_hbm_tokens=-128),
        dict(prefill_hbm_tokens=True),
        dict(prefill_hbm_gib=True),
        dict(prefill_hbm_gib=float("inf")),
        dict(prefill_hbm_gib=-1),
        dict(prefill_hbm_gib=0.0001),
        dict(prefill_hbm_tokens=128, prefill_hbm_gib=1),
        dict(prefill_hbm_tokens=128, logical_history_to_target_ratio=0),
        dict(prefill_hbm_tokens=128, resident_threshold=0),
    ):
        with pytest.raises(ValueError):
            parse(**invalid)


def test_lru_hits_are_protected_and_recycle_invalidates():
    cache = directory.PrefillPageCache(10, 3)
    slots = Pool(5)
    slots.on_recycle = cache.discard
    a, b, c, d, e = slots.take(5)
    assert cache.acquire([a, b, c]) == ([10, 11, 12], [(0, 3)])
    # A hit at the end of this lookup must survive two earlier misses.
    assert cache.acquire([d, e, a]) == ([11, 12, 10], [(0, 2)])
    assert list(directory.page_runs([11, 12, 10])) == [(0, 11, 2), (2, 10, 1)]
    slots.retain([a])
    slots.recycle(slots.release([a]))
    assert cache.acquire([a])[1] == []
    slots.recycle(slots.release([a]))
    assert slots.take(1) == [a]
    assert cache.acquire([a])[1] == [(0, 1)]


@pytest.fixture
def serve():
    managers = []

    def make(budget, width=1, *, interleaved=False):
        names = tuple(f"l{i}" for i in range(4 if interleaved else 1))
        pool = fixture.Pool(names, 3, 16384, "cpu")
        hot = fixture.Window(
            pool,
            512,
            8192,
            native=lambda *a: a[14].zero_(),
            group_sizes=(1,) * 4 if interleaved else (width,),
            hbm_groups=((0, 1, 2, 3),) if interleaved else None,
            resident_threshold=128,
            defer_target_pool=True,
        )
        pool.policy = hot
        per_request = hot.slot_capacity // 128
        hot.allocate_target_pool(per_request * 2 + budget, prefill_pages=budget)
        if interleaved:
            assert width == 4
            runtime = PackedBytes(1 << 30)
            runtime.reads = []
            reader = packed.PackedGetRuntime(runtime, "direct", owns_native=False)
            original = runtime.batch_get

            def track(*args, **kwargs):
                if int(args[-3][0]):
                    runtime.reads.append(int(args[-3][0]))
                return original(*args, **kwargs)

            runtime.batch_get = track
            caches = tuple(helpers.layout(656, name) for name in names)
            key = (656, 512)
            writer = fixture.Writer({key: reader}, {key: 256}, caches, dict(zip(names, hot.hot, strict=True)))
            for group in writer.groups:
                group.runtime_id = key
            writer.configure_packed_put(((0, 1, 2, 3),))
        else:
            cache = helpers.layout(656 * width, names[0])
            plane = replace(cache.planes[0], shape=(hot.hot[0].shape[0] // width, 128, 1, 656 * width))
            cache = replace(cache, planes=(plane,), layer_names=tuple(f"l{i}" for i in range(width)))
            runtime = Runtime(width)
            key = (656 * width, 128)
            writer = fixture.Writer({key: runtime}, {key: 256}, (cache,), {names[0]: hot.hot[0]})
        manager = fixture.Manager(writer)
        managers.append(manager)
        writer.feedback = manager
        manager.bind_device_pool(pool)
        archive = fixture.Archive(writer)
        assert archive.capacity.hbm_pages == per_request * 2
        assert archive.capacity.offload_pages == per_request
        assert hot.stage_start == (per_request * 2 + budget + 1) * 128
        requests = {}

        def bind(name, row=0):
            first = 1 + row * per_request
            hot.hbm_bindings[name] = (False, tuple(range(first, first + per_request)))

        def chunk(name, start, count, prompt, *, salt=0, decode=None):
            requests[name] = NS(num_computed_tokens=start, num_prompt_tokens=prompt, block_ids=(list(range(64)),))
            scheduled = {name: count}
            if decode is not None:
                requests[decode].num_computed_tokens = requests[decode].num_prompt_tokens
                scheduled[decode] = 1
            writer.prepare_requests(requests, scheduled)
            manager.prepare(tuple(scheduled), scheduled, padded_requests=len(scheduled))
            p = hot.plans[name]
            # CPU equivalent of the prolog, including interleaved lane addresses.
            slots = hot.all_writes[p.begin : p.stop]
            for lane in range(width):
                values = (torch.arange(start, start + count) + salt + 19 * lane).remainder(127).to(torch.int8)
                hot.hot[0].view(-1, width, 656)[slots, lane] = values[:, None]
            q = torch.zeros(sum(scheduled.values()), 1)
            topk = torch.zeros(q.shape[0], 1, 2048, dtype=torch.int32)
            lengths = torch.tensor([requests[r].num_computed_tokens + n for r, n in scheduled.items()])
            metadata = NS(seq_lens=lengths)

            def sfa(impl, q, rope, caches, indices, meta, qend, kend, *, block_table, **kwargs):
                if q.shape[0] != count:
                    return q
                assert kend.tolist() == [p.end]
                pos = torch.arange(p.end)
                physical = block_table[0, pos // 128] * 128 + pos % 128
                actual = caches[0].view(-1, 656)[physical, 0]
                base = pos + salt
                torch.testing.assert_close(actual, (base + 19 * impl.lane).remainder(127).to(torch.int8))
                return q

            module = NS(DeviceOperator=NS(execute_sparse_flash_attention_process=sfa))
            with patch.dict(sys.modules, {"vllm_ascend.device.device_op": module}):
                for lane in range(width):
                    impl = NS(kvaf_group_offset=0 if interleaved else lane, lane=lane)
                    hot.attention(impl, lane if interleaved else 0, q, q, topk, metadata, None)
            writer.put_requests(requests, scheduled)
            return p

        bind("a")
        return NS(hot=hot, writer=writer, runtime=runtime, chunk=chunk, bind=bind, archive=archive)

    yield make
    for manager in managers:
        manager.close()


@pytest.mark.parametrize("width", (1, 4))
@pytest.mark.parametrize("budget,reads", [(0, [128, 384, 512]), (2, [128, 256]), (5, [])])
def test_unaligned_chunk_reads_and_incremental_put(serve, width, budget, reads):
    s = serve(budget, width)
    for start, n in ((0, 129), (129, 255), (384, 128), (512, 129)):
        s.chunk("a", start, n, 641)
    assert s.runtime.reads == reads
    assert s.writer.put_pages == 5 * width
    assert s.hot.prefill_hot_ranges["a"] == (0, 640)
    assert len(s.runtime.pages) == 5
    assert int(s.hot.hot[0].view(-1, width, 656)[128 + 639, 0, 0]) == 639 % 127
    abc = s.hot._hbm_slot("a", s.hot.tail_start + 640 % s.hot.tail_tokens)
    assert int(s.hot.hot[0].view(-1, width, 656)[abc, 0, 0]) == 640 % 127


@pytest.mark.parametrize("width", (1, 4))
def test_prefix_archive_replay_lru_eviction_and_key_reuse(serve, width):
    s = serve(2, width)
    s.chunk("a", 0, 256, 256)
    s.archive.retain_pages("a", {0: 41, 1: 42})
    s.writer.release_requests(("a",))
    s.archive.borrow_pages("b", (41, 42))
    s.bind("b")
    s.chunk("b", 256, 3, 259)
    # Both the new prompt and the Decode window reused the archived HBM copy.
    assert not s.runtime.reads
    s.writer.release_requests(("b",))
    s.bind("other")
    s.chunk("other", 0, 128, 128, salt=63)
    s.writer.release_requests(("other",))
    s.archive.borrow_pages("c", (41, 42))
    s.bind("c")
    s.chunk("c", 256, 129, 513)
    s.chunk("c", 385, 128, 513)
    # One page imported on the first step, one uncached tail on the next.
    assert s.runtime.reads == [128, 128]
    s.archive.release_pages((41, 42))
    assert len(s.runtime.pages) == 4  # borrower still holds the pages
    s.writer.release_requests(("c",))
    assert not s.runtime.pages
    assert not s.hot.prefill_cache._lru
    s.bind("new")
    s.chunk("new", 0, 256, 512, salt=41)
    s.chunk("new", 256, 256, 512, salt=41)


def test_mixed_decode_and_prefill_have_disjoint_target_pages(serve):
    s = serve(4)
    s.chunk("a", 0, 256, 256)
    s.bind("b", row=1)
    s.chunk("b", 0, 256, 512, salt=7)
    plan = s.chunk("b", 256, 256, 512, salt=7, decode="a")
    assert s.hot.decode_frames[0].request_ids == ("a",)
    assert not s.hot.plans["b"].resident
    assert set(plan.cached_pages).isdisjoint(s.hot.hbm_bindings["a"][1] + s.hot.hbm_bindings["b"][1])
    assert max(plan.cached_pages) < s.hot.stage_start // 128
    assert sum(s.runtime.reads) == 0


def test_final_pool_rejects_unadmittable_budget():
    pool = fixture.Pool(("t",), 3, 16384, "cpu")
    hot = fixture.Window(
        pool, 512, 8192, native=object(), resident_threshold=8192, spec_tokens=3, defer_target_pool=True
    )
    with pytest.raises(ValueError, match="Maximum Prefill budget"):
        hot.allocate_target_pool(70, prefill_pages=4)
    hot.allocate_target_pool(70, prefill_pages=3)
    assert hot.prefill_pages == 3


def test_interleaved_hbm_packed_put_and_independent_layer_get(serve):
    s = serve(2, 4, interleaved=True)
    s.chunk("a", 0, 256, 512)
    s.chunk("a", 256, 256, 512)
    assert not s.runtime.reads
    s.archive.retain_pages("a", {0: 41, 1: 42, 2: 43})
    s.writer.release_requests(("a",))
    s.hot.prefill_cache.discard(list(s.runtime.pages))
    s.archive.borrow_pages("b", (41, 42, 43))
    s.bind("b")
    s.chunk("b", 384, 128, 512)
    # Each lane imports two pages once, seeds the remaining hot page, and reads the uncached tail.
    assert sorted(s.runtime.reads) == [128] * 8 + [256] * 4
    s.writer.release_requests(("b",))
    s.archive.release_pages((41, 42, 43))
    assert not s.hot.prefill_cache._lru


def test_import_failure_invalidates_reserved_copies(serve):
    s = serve(3)
    s.chunk("a", 0, 384, 512)
    s.hot.prefill_cache.discard(list(s.runtime.pages))
    with (
        patch.object(s.runtime, "batch_get", side_effect=RuntimeError("DDR failure")),
        pytest.raises(RuntimeError, match="DDR failure"),
    ):
        s.chunk("a", 384, 128, 512)
    assert not s.hot.prefill_cache._lru
    s.chunk("a", 384, 128, 512)
    assert s.runtime.reads == [384]


def test_disjoint_import_misses_use_one_get(serve):
    s = serve(4)
    s.chunk("a", 0, 512, 640)
    keys = s.writer.requests["a"][0].keys
    s.hot.prefill_cache.discard([keys[0], keys[2]])
    s.chunk("a", 512, 128, 640)
    assert s.runtime.reads == [256]
