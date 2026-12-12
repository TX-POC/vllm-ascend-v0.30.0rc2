# SPDX-License-Identifier: Apache-2.0
"""Exercise Prefill prefix and staging reads on device with a tensor-backed DDR source."""

from types import SimpleNamespace as NS

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.distributed.kv_transfer.kvaf.cache_policy import KVCachePolicy
from vllm_ascend.distributed.kv_transfer.kvaf.layout import BLOCK_SIZE, TOKEN_BYTES, TOPK
from vllm_ascend.distributed.kv_transfer.kvaf.state import DeviceCacheState


@pytest.mark.parametrize("budget", [1, 3])
def test_prefill_hbm_chunk_replay(monkeypatch, budget):
    pool = DeviceCacheState(("l0",), 2, 16384, "npu")
    policy = KVCachePolicy(pool, 256, 8192, native=object(), resident_threshold=128, defer_target_pool=True)
    policy.allocate_target_pool(80, prefill_pages=budget)
    policy.only_decode = False
    policy.attention_caches = policy.hot
    policy.get_outputs = policy.hbm.outputs
    policy.get_output_lanes = (0,)
    block = BLOCK_SIZE
    calls = []

    def batch_get(addresses, valid, indices, offsets, count, destinations, output, *, synchronize):
        assert not synchronize
        # The test synchronizes for inspection only. All data movement stays on the NPU.
        n = int(count.cpu()[0])
        calls.append(n)
        pos = addresses[indices[:n].long()] + offsets[:n] // TOKEN_BYTES
        value = (pos % 127).to(torch.uint8).view(-1, 1).expand(-1, TOKEN_BYTES).contiguous()
        output.index_copy_(0, destinations[:n].long(), value)

    state = NS(keys=[8, 9], addresses=[0, block])
    policy.writer = NS(
        groups=[NS(runtime_key="k")],
        runtimes={"k": NS(batch_get=batch_get)},
        requests={"p": [state]},
    )
    policy.addresses[1, 0, :2] = torch.tensor(state.addresses, device="npu")
    policy.valid[1, 0, :2].fill_(1)
    q = torch.zeros((block, 1), device="npu")
    topk = torch.zeros((block, 1, TOPK), device="npu", dtype=torch.int32)
    metadata = NS(seq_lens=torch.tensor([3 * block], device="npu", dtype=torch.int32))

    def sfa(impl, q, rope, caches, indices, meta, qend, kend, *, block_table, **kwargs):
        pos = torch.arange(3 * block, device="npu")
        slots = block_table[0, pos // block].long() * block + pos % block
        torch.testing.assert_close(caches[0].view(-1, TOKEN_BYTES)[slots, 0].cpu(), (pos % 127).to(torch.int8).cpu())
        return q

    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", sfa)
    for _ in range(2):
        p = NS(
            request="p",
            owner=1,
            start=2 * block,
            end=3 * block,
            begin=0,
            stop=block,
            decode=False,
            stage=policy.stage_start,
            warm_prefix=None,
            hot_seed_tokens=0,
            key_end=metadata.seq_lens,
            query_end=metadata.seq_lens - 2 * block,
        )
        policy.plans = {"p": p}
        policy._prepare_prefill_prefix(p)
        stage = policy.hot[0].view(-1, TOKEN_BYTES)[p.stage : p.stage + block]
        stage.copy_((torch.arange(p.start, p.end, device="npu") % 127).to(torch.int8)[:, None].expand_as(stage))
        policy.attention(NS(), 0, q, q, topk, metadata, None)
    assert calls == ([block, block, block] if budget == 1 else [2 * block])
