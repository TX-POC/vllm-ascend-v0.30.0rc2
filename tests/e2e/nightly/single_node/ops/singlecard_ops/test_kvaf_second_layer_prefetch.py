# SPDX-License-Identifier: Apache-2.0
"""NPU graph replay for decode index sharing and layerwise prefetch.

The transport stand-in tests stream ordering and freshness; its timings
do not represent model throughput or the real KVAF network backend."""

from types import SimpleNamespace as NS

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.distributed.kv_transfer.kvaf.cache_policy import KVCachePolicy
from vllm_ascend.distributed.kv_transfer.kvaf.layout import BLOCK_SIZE, TOKEN_BYTES, TOPK
from vllm_ascend.distributed.kv_transfer.kvaf.state import DeviceCacheState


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
