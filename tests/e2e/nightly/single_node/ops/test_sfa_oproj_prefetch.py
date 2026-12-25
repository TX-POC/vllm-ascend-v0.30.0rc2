# SPDX-License-Identifier: Apache-2.0
"""Compare A5 SFA output projection with and without CMO on the same weights."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.attention import sfa_v1 as sfa
from vllm_ascend.ops.linear import AscendRowParallelLinear
from vllm_ascend.quantization import method_adapters

HEADS, LATENT, VALUE, HIDDEN = 128, 512, 128, 6144
LAYERS, REPLAYS = 4, 30


def _make_layer():
    # Construct the TP1 row-parallel forward without loading a checkpoint.
    impl = sfa.AscendSFAImpl.__new__(sfa.AscendSFAImpl)
    impl.local_num_heads, impl.kv_lora_rank, impl.v_head_dim = HEADS, LATENT, VALUE
    impl.W_UV = torch.randn(HEADS, LATENT, VALUE, dtype=torch.bfloat16).mul_(LATENT**-0.5).npu()
    impl.tp_size = 1
    impl._is_mtp_layer = impl.rl_weight_update_enabled = False
    impl.vllm_config = SimpleNamespace(lora_config=None)
    scheme_cls = sfa.AscendW8A8MXFP8DynamicLinearMethod
    scheme = scheme_cls.__new__(scheme_cls)
    scheme.group_size, scheme.dynamic_mx_quant_scale_alg = 32, 0
    layer = AscendRowParallelLinear.__new__(AscendRowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.quant_method = method_adapters.AscendLinearMethod(scheme)
    layer.prefix = "self_attn.o_proj"
    layer.tp_size, layer.tp_rank = 1, 0
    layer.custom_op = layer.bias = None
    layer.input_is_parallel = layer.return_bias = True
    layer.skip_bias_add = layer.reduce_results = False
    width = HEADS * VALUE
    weight = torch.randn(HIDDEN, width, dtype=torch.bfloat16).mul_(width**-0.5).npu()
    w, scale = torch_npu.npu_dynamic_mx_quant(weight, dst_type=torch.float8_e4m3fn, scale_alg=0)
    layer.weight = torch_npu.npu_format_cast(
        w.t().contiguous(), sfa.ACL_FORMAT_FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn
    )
    layer.weight_scale = scale.view(torch.uint8).transpose(0, 1).contiguous()
    impl.o_proj = layer
    return impl


@pytest.mark.parametrize("tokens", [32, 96])
@torch.inference_mode()
def test_oproj_cmo_graph(tokens, monkeypatch, record_property):
    if sfa.get_current_hardware_profile().device_adaptor_family != sfa.DeviceAdaptorFamily.FP8_OPTIMIZED:
        pytest.skip("Requires A5")
    if not callable(getattr(torch_npu, "npu_prefetch", None)):
        pytest.skip("torch_npu lacks npu_prefetch")
    monkeypatch.setattr(method_adapters, "oproj_tp_enable", lambda: False)
    monkeypatch.setattr(method_adapters, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(sfa, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False))
    layers = [_make_layer() for _ in range(LAYERS)]
    x = torch.randn(tokens, HEADS, LATENT, dtype=torch.bfloat16).npu()
    metadata = SimpleNamespace(
        num_actual_tokens=tokens, num_prefills=0, attn_state=sfa.AscendAttentionState.SpecDecoding
    )
    outputs = torch.empty((LAYERS, tokens, HIDDEN), dtype=x.dtype, device=x.device)

    def run():
        for i, impl in enumerate(layers):
            inputs = impl._prepare_o_proj_input(x, None, metadata)
            impl._finalize_o_proj(inputs, outputs[i], False)

    run()
    expected = outputs.clone()
    torch.npu.synchronize()
    limit_mib = sfa.envs.VLLM_ASCEND_OPROJ_PREFETCH_MIB
    record_property("oproj_prefetch_limit_mib", limit_mib)
    for enabled in (False, True):
        monkeypatch.setenv("VLLM_ASCEND_ENABLE_OPROJ_PREFETCH", str(int(enabled)))
        for impl in layers:
            impl._init_oproj_prefetch()
            assert (impl._oproj_prefetch_stream is not None) == enabled
            if enabled:
                assert impl._oproj_prefetch_limit_bytes == limit_mib * 1024 * 1024
        main = torch.npu.Stream()
        with torch.npu.stream(main):
            for _ in range(3):
                run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=main):
            run()
        outputs.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(outputs.cpu(), expected.cpu(), rtol=0, atol=0)
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(REPLAYS):
            graph.replay()
        end.record()
        torch.npu.synchronize()
        layer_us = start.elapsed_time(end) * 1000 / (REPLAYS * LAYERS)
        record_property(f"prefetch_{int(enabled)}_us", layer_us)
        print(f"M={tokens} prefetch_limit_mib={limit_mib if enabled else 0} mean_us_per_layer={layer_us:.3f}")
