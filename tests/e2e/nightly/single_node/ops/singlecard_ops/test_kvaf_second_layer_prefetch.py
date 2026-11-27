# SPDX-License-Identifier: Apache-2.0
"""NPU graph replay for decode index sharing and layerwise prefetch.

The transport stand-in tests stream ordering and freshness; its timings
do not represent model throughput or the real KVAF network backend."""

from types import SimpleNamespace as NS

import pytest
import torch
import torch_npu  # noqa: F401

from tests.kvaf_test_utils import load_sfa_selection
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.distributed.kv_transfer.kvaf.cache_policy import KVCachePolicy
from vllm_ascend.distributed.kv_transfer.kvaf.layout import BLOCK_SIZE, TOKEN_BYTES, TOPK, bind_decode_index_groups
from vllm_ascend.distributed.kv_transfer.kvaf.state import DeviceCacheState


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("owner_2d", [False, True])
def test_layerwise_prefetch_graph_replay_and_timing(monkeypatch, enabled, owner_2d):
    names = tuple(f"l{i}" for i in range(4))
    pool = DeviceCacheState(names, 3, 16384, "npu")
    hot = KVCachePolicy(pool, 16, 8192, native=lambda *args: args[14].zero_())
    hot.attention_caches = hot.hot
    hot.bytes_outputs = [cache.view(torch.uint8).view(-1, TOKEN_BYTES) for cache in hot.hot]
    remote = [torch.zeros((3, hot.history_capacity, TOKEN_BYTES), dtype=torch.uint8, device="npu") for _ in names]
    positions = torch.arange(hot.history_capacity, dtype=torch.int32, device="npu")
    scratch = torch.empty_like(remote[0])
    calls = []

    def batch_get(addresses, valid, indices, offsets, count, destinations, output, **kwargs):
        layer = next(i for i, target in enumerate(hot.bytes_outputs) if output.data_ptr() == target.data_ptr())
        calls.append((layer, torch.npu.current_stream()))
        # Shared SDK state may not be used by overlapping Gets. Real device
        # copies exercise the stream dependencies; ABC is never overwritten.
        scratch.copy_(remote[layer])
        history = output[: 3 * hot.slot_capacity].view(3, hot.slot_capacity, TOKEN_BYTES)[:, : hot.history_capacity]
        history.copy_(scratch)

    hot.writer = NS(
        runtimes={(TOKEN_BYTES, BLOCK_SIZE): NS(batch_get=batch_get)},
        groups=[NS(geometry=(TOKEN_BYTES, BLOCK_SIZE), runtime_key=(TOKEN_BYTES, BLOCK_SIZE)) for _ in names],
    )
    impls = [NS(kvaf_hot=(hot, i), kvaf_group_offset=0) for i in range(4)]
    for impl in impls:
        impl.kvaf_index_owner = impls[0]
    hot.bind_second_layer_prefetch(enumerate(impls), enabled=enabled)
    for maps in pool.views.values():
        maps.token_to_slot[1:].copy_(torch.arange(pool.max_tokens, dtype=torch.int32, device="npu")[None, :])
    hot.query_bases[:4].fill_(pool.max_tokens)
    hot.query_bases[4:8].fill_(2 * pool.max_tokens)
    hot.query_bases[8:12].fill_(1)
    ends = torch.tensor([4, 8, 12], dtype=torch.int32, device="npu")
    hot.inputs["query_ends"].copy_(ends)
    metadata = NS(num_prefills=0, cum_query_lens=ends, seq_lens=torch.tensor([4096, 4096, 0], device="npu"))
    topk = torch.zeros((12, 1, TOPK), dtype=torch.int32, device="npu")
    owners = torch.tensor([1] * 4 + [2] * 4 + [0] * 4, dtype=torch.int64, device="npu")
    q = torch.zeros((12, 1, 1), device="npu")
    outputs = [torch.empty_like(q) for _ in names]

    def sfa(impl, query, rope, caches, mapped, *args, **kwargs):
        slots = owners * hot.slot_capacity + mapped.view(12, -1)[:, 0].to(torch.int64)
        return caches[0].view(-1, TOKEN_BYTES)[slots, 0].to(query.dtype).view_as(query)

    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", sfa)

    def forward():
        for layer, (impl, output) in enumerate(zip(impls, outputs)):
            selected = topk[:, 0] if owner_2d and layer == 0 else topk
            output.copy_(
                hot.attention(impl, layer, q, q, selected, metadata, ends, full_graph=True, prefetch_allowed=True)
            )
        assert hot.pending_prefetch is None

    def update_inputs(turn):
        values = torch.arange(12, dtype=torch.int32, device="npu") + turn * 13
        values[8:] = -1
        topk.copy_(values[:, None, None].expand_as(topk))
        for layer, archive in enumerate(remote):
            payload = (positions + layer * 29 + turn).remainder(127).to(torch.uint8)
            archive[1:].copy_(payload[None, :, None])
            # The consumer's own prolog writes ABC; history prefetch must not.
            hot.hot[layer].view(-1, TOKEN_BYTES)[hot.slot_capacity + hot.history_capacity].fill_(layer + 1)
        return values

    update_inputs(0)
    forward()
    torch.npu.synchronize()
    if enabled:
        assert calls[0][1] != hot.prefetch_stream
        assert all(stream == hot.prefetch_stream for layer, stream in calls if layer in (1, 2, 3))
    assert [layer for layer, _ in calls] == [0, 1, 2, 3]
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward()
    for turn in (1, 7, 2):
        values = update_inputs(turn)
        graph.replay()
        torch.npu.synchronize()
        for layer, output in enumerate(outputs):
            expected = torch.where(values >= 0, (values + layer * 29 + turn) % 127, 0).to(q.dtype)
            torch.testing.assert_close(output.flatten(), expected)
            abc = hot.hot[layer].view(-1, TOKEN_BYTES)[hot.slot_capacity + hot.history_capacity]
            assert torch.all(abc == layer + 1)

    # An optional server-side comparison can run this test with pytest -s.
    repetitions = 20
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repetitions):
        graph.replay()
    end.record()
    end.synchronize()
    milliseconds = start.elapsed_time(end) / repetitions
    print(f"synthetic KVAF history-copy benchmark: prefetch={enabled} ms/forward={milliseconds:.3f}")


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("hbm_group_size", [1, 4])
def test_shared_lidu_plan_real_prepare_graph_replay(monkeypatch, prefetch, hbm_group_size):
    """Real LIDU plus descriptor-driven tensor transport, without a CPU service.

    Unlike the history-copy test, the transport consumes actual indices,
    offsets, miss_count and output_indices, including nonzero-offset table
    views. SFA remains a byte reader; this is not a network/model accuracy test.
    """
    native = pytest.importorskip("nanovllm_dsa_lidu_fused_batch_get_prepare_mtp")
    pool = DeviceCacheState(tuple(f"l{i}" for i in range(4)), 3, 16384, "npu")
    native_calls = []

    def prepare(*args):
        native_calls.append(args[20])
        return native.lidu_fused_batch_get_prepare_mtp_out(*args)

    hot = KVCachePolicy(pool, 16, 8192, native=prepare, hbm_groups=((0, 1, 2, 3),) if hbm_group_size == 4 else None)
    hot.attention_caches = hot.hot
    hot.bytes_outputs = hot.hbm.outputs
    capacity = pool.max_requests * TOPK * 4
    scratch = torch.empty((capacity, TOKEN_BYTES), dtype=torch.uint8, device="npu")
    row_ids = torch.arange(pool.max_requests * 4 * pool.max_tokens, device="npu")
    remote = row_ids % pool.max_tokens + (row_ids // pool.max_tokens % 4) * 29 + row_ids // (4 * pool.max_tokens) * 53
    remote = remote.remainder(127).to(torch.uint8)
    remote[0] = 0
    tasks = torch.arange(capacity, device="npu")
    get_calls = []

    def batch_get(addresses, valid, indices, offsets, count, destinations, output, **kwargs):
        layer = next(i for i, target in enumerate(hot.bytes_outputs) if target.data_ptr() == output.data_ptr())
        get_calls.append(layer)
        assert addresses.data_ptr() == hot.addresses.data_ptr() + layer * hot.qcap * addresses.element_size()
        assert valid.data_ptr() == hot.valid.data_ptr() + layer * hot.qcap
        active = tasks < count[0]
        safe_indices = torch.where(active, indices.long(), 0)
        source = addresses[safe_indices] + torch.where(active, offsets.long(), 0) // TOKEN_BYTES
        target = torch.where(active, destinations.long(), 0)
        scratch.copy_(remote[source][:, None].expand(-1, TOKEN_BYTES))
        output.index_copy_(0, target, scratch)

    hot.writer = NS(
        runtimes={(TOKEN_BYTES, BLOCK_SIZE): NS(batch_get=batch_get)},
        groups=[NS(geometry=(TOKEN_BYTES, BLOCK_SIZE), runtime_key=(TOKEN_BYTES, BLOCK_SIZE)) for _ in range(4)],
    )
    impls = [NS(kvaf_hot=(hot, i), kvaf_group_offset=0, skip_topk=i != 0) for i in range(4)]
    for impl in impls:
        impl.kvaf_index_owner = impls[0]
    hot.bind_shared_plans(enumerate(impls))
    hot.bind_second_layer_prefetch(enumerate(impls), enabled=prefetch)
    pages = torch.arange(hot.addresses.numel(), device="npu") * BLOCK_SIZE
    hot.addresses.copy_(pages.view_as(hot.addresses))
    hot.valid.fill_(1)
    hot.inputs["entries"][:2].copy_(torch.tensor([1, 2], device="npu"))
    hot.inputs["query_ends"].copy_(torch.tensor([4, 8, 12], device="npu"))
    hot.inputs["budgets"][:2].fill_(hot.slot_capacity)
    hot.inputs["lengths"][:2].fill_(4096)
    hot.inputs["logical"][:2].fill_(4096)
    for row, owner in enumerate((1, 2)):
        blocks = torch.arange(hot.slot_capacity // BLOCK_SIZE, device="npu") + owner * hot.slot_capacity // BLOCK_SIZE
        hot.inputs["blocks"][:, row, : blocks.numel()].copy_(blocks[None, :])
    hot.query_bases[:4].fill_(pool.max_tokens)
    hot.query_bases[4:8].fill_(2 * pool.max_tokens)
    ends = hot.inputs["query_ends"]
    metadata = NS(num_prefills=0, cum_query_lens=ends, seq_lens=torch.tensor([4096, 4096, 0], device="npu"))
    selected = torch.empty((12, 1, TOPK), dtype=torch.int32, device="npu")
    query = torch.zeros((12, 1, 1), device="npu")
    owners = torch.tensor([1] * 4 + [2] * 4 + [0] * 4, device="npu")
    outputs = [torch.empty_like(query) for _ in range(4)]

    def sfa(impl, q, rope, caches, mapped, *args, **kwargs):
        slots = owners * hot.slot_capacity * hbm_group_size + mapped.view(12, -1)[:, 0].long()
        return caches[0].view(-1, TOKEN_BYTES)[slots, 0].float().view_as(q)

    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", sfa)

    def forward():
        for layer in range(4):
            topk = selected[:, 0] if layer == 0 else selected
            outputs[layer].copy_(
                hot.attention(
                    impls[layer], layer, query, query, topk, metadata, ends, full_graph=True, prefetch_allowed=True
                )
            )
        assert hot.pending_prefetch is None

    def update(turn):
        tokens = torch.arange(12, dtype=torch.int32, device="npu") * 19 + 101 + turn * 31
        tokens[8:] = -1
        selected.copy_(tokens[:, None, None].expand_as(selected))
        base = turn % 3 * TOPK
        candidates = torch.arange(TOPK, dtype=torch.int32, device="npu") + base
        hot.spare_slots.copy_(candidates[None, None, :].expand_as(hot.spare_slots))
        hot.spare_bitmap.zero_()
        hot.spare_bitmap[:, :, base // 32 : (base + TOPK) // 32].fill_(-1)
        return tokens

    update(0)
    forward()
    torch.npu.synchronize()
    native_calls.clear()
    get_calls.clear()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward()
    assert native_calls == [0]
    assert get_calls == [0, 1, 2, 3]
    views = tuple(view.data_ptr() for view in hot.get_addresses)
    for turn in (1, 7, 2, 2):
        tokens = update(turn)
        graph.replay()
        torch.npu.synchronize()
        for layer, output in enumerate(outputs):
            expected = torch.where(tokens >= 0, (tokens + layer * 29 + owners * 53) % 127, 0)
            torch.testing.assert_close(output.flatten(), expected.float())
        assert tuple(view.data_ptr() for view in hot.get_addresses) == views
    # Replay must use the captured owner LIDU, not re-enter Python callbacks.
    assert native_calls == [0]
    assert get_calls == [0, 1, 2, 3]


AscendSFAImpl = load_sfa_selection(torch, AscendAttentionState)


class DeviceIndexer:
    topk_tokens = TOPK

    def __init__(self, layer, hidden):
        self.layer = layer
        self.cache = torch.empty_like(hidden)
        self.writes = 0
        self.selections = 0

    def __call__(self, hidden, q_c, k_hidden, metadata, *, compute_topk, attn_q_gather_handle):
        self.cache.copy_(k_hidden)
        self.writes += 1
        if not compute_topk:
            return None
        self.selections += 1
        positions = torch.where(hidden >= 0, hidden + self.layer, hidden)
        return positions.expand(-1, TOPK).unsqueeze(1).contiguous()


@pytest.mark.parametrize("state", [AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding])
def test_four_layer_decode_eager_and_graph_replay(state):
    hidden = torch.arange(12, dtype=torch.int32, device="npu").view(-1, 1)
    # Exercise the model-wide aliased TopK buffer as well as group boundaries.
    buffer = torch.empty((12, TOPK), dtype=torch.int32, device="npu")
    impls = []
    outputs = []
    for layer in range(8):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl._is_mtp_layer = False
        impl.skip_topk = False
        impl.has_indexer = True
        impl.use_index_cache = False
        impl.indexer = DeviceIndexer(layer, hidden)
        impl.topk_indices_buffer = buffer
        impl.kvaf_index_owner = None
        impls.append(impl)
        outputs.append(torch.empty((12, 1, TOPK), dtype=torch.int32, device="npu"))
    bind_decode_index_groups(enumerate(impls), 4)
    metadata = NS(num_prefills=0, num_actual_tokens=12, attn_state=state)
    parallel = NS(topk_num_tokens=12)

    def forward():
        for impl, output in zip(impls, outputs):
            output.copy_(impl._select_topk_indices(hidden, hidden, hidden, NS(), metadata, parallel))

    forward()
    self_counts = [impl.indexer.selections for impl in impls]
    assert self_counts == [1, 0, 0, 0, 1, 0, 0, 0]
    assert [impl.indexer.writes for impl in impls] == [1] * 8
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward()
    # Two MTP requests, four query positions each, then a padded request;
    # change row ordering and selections on each replay at fixed addresses.
    for values in (
        [100, 101, 102, 103, 200, 201, 202, 203, -1, -1, -1, -1],
        [300, 301, 302, 303, 110, 111, 112, 113, -1, -1, -1, -1],
    ):
        hidden.copy_(torch.tensor(values, dtype=torch.int32, device="npu").view(-1, 1))
        graph.replay()
        torch.npu.synchronize()
        for layer, (impl, output) in enumerate(zip(impls, outputs)):
            expected = torch.tensor(values, dtype=torch.int32)
            expected = torch.where(expected >= 0, expected + layer // 4 * 4, expected)
            torch.testing.assert_close(output.cpu(), expected[:, None, None].expand(-1, 1, TOPK))
            torch.testing.assert_close(impl.indexer.cache.cpu().flatten(), torch.tensor(values, dtype=torch.int32))
