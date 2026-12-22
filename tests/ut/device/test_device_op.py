import math
import os
from unittest import mock

import pytest
import torch

from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("shape", [(2, 8), (2, 3, 8), (2, 1, 3, 8)])
@pytest.mark.parametrize("inverse", [False, True])
def test_partial_rotary_preserves_storage_and_adapts_native_signature(device, shape, inverse):
    x = torch.randn(shape)
    cos, sin = torch.randn(2, 1, 1, 4), torch.randn(2, 1, 1, 4)
    with (
        mock.patch(
            "vllm_ascend.device.device_op.get_current_hardware_profile", return_value=get_hardware_profile(device)
        ),
        mock.patch.object(torch.ops._C_ascend, "inplace_partial_rotary_mul", create=True) as op,
    ):
        result = BaseDeviceAdaptor.apply_partial_rotary_inplace(x, cos, sin, start=4, end=8, inverse=inverse)
    assert result is x
    work, actual_cos, actual_sin = op.call_args.args
    assert work.ndim == 4
    assert work.data_ptr() == x.data_ptr()
    assert actual_cos is cos
    assert op.call_args.kwargs["partial_slice"] == [4, 8]
    if device == AscendDeviceType.A5:
        assert "negate_sin" not in op.call_args.kwargs
        torch.testing.assert_close(actual_sin, -sin if inverse else sin)
    else:
        assert actual_sin is sin
        assert op.call_args.kwargs["negate_sin"] is inverse


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("custom_ops", [False, True])
def test_rms_norm_cast_only_uses_supported_fused_operator(device, custom_ops):
    x, weight = torch.randn(2, 8), torch.ones(8)
    outputs = (x, x.float())
    with (
        mock.patch(
            "vllm_ascend.device.device_op.get_current_hardware_profile", return_value=get_hardware_profile(device)
        ),
        mock.patch("vllm_ascend.utils.enable_custom_op", return_value=custom_ops),
        mock.patch.object(torch.ops._C_ascend, "npu_rms_norm_cast", create=True, return_value=outputs) as op,
    ):
        result = BaseDeviceAdaptor.rms_norm_cast(x, weight, 1e-6)
    if device == AscendDeviceType.A3 and custom_ops:
        assert result is outputs
        op.assert_called_once_with(x, weight, 1e-6)
    else:
        assert result is None
        op.assert_not_called()


@pytest.mark.parametrize("width,lane", [(1, 0), (4, 1)])
@pytest.mark.parametrize("counts", [(1, 1), (1, 4), (4, 4)])
def test_glm53_maps_slots_by_request(width, lane, counts):
    # The same local slots belong to different, non-contiguous HBM pages.
    pages = torch.tensor([[2, 6], [7, 3]], dtype=torch.int32)
    table = (pages[:, :, None] * width + torch.arange(width, dtype=torch.int32)).reshape(2, -1)
    # Include both sides of a page boundary, an out-of-table slot and padding.
    slots = torch.tensor([3, 127, 128, 130, 256, -1], dtype=torch.int32)
    indices = (slots * width + lane).clamp_min(-1).repeat(sum(counts), 1, 1)
    ends = torch.tensor([counts[0], sum(counts)], dtype=torch.int32)
    q = torch.zeros(sum(counts), 1, 1)
    kv = torch.empty(8 * width, 128, 1, 656, dtype=torch.int8)
    with mock.patch.object(torch.ops._C_ascend, "npu_glm53_hybrid_sparse_mla", create=True) as op:
        op.return_value = (q, None, None, None)
        BaseDeviceAdaptor.execute_sparse_flash_attention_process(
            mock.Mock(is_glm53_hybrid=True, scale=1.0, kvaf_hot=None),
            q,
            q,
            (kv,),
            indices,
            mock.Mock(block_size=128),
            ends,
            torch.tensor([60, 130000]),
            block_table=table,
        )

    # Reference the write layout: translate the base page before interleaving.
    expected = pages[:, slots[:4] // 128] * 128 + slots[:4] % 128
    expected = (expected * width + lane).repeat_interleave(torch.tensor(counts), dim=0)
    args = op.call_args.kwargs
    torch.testing.assert_close(args["sparse_indices"][:, :4], expected)
    assert (args["sparse_indices"][:, 4:] == -1).all()
    torch.testing.assert_close(args["topk_length"], torch.full((sum(counts),), 4, dtype=torch.int32))
    torch.testing.assert_close(args["seqused_kv"], torch.full_like(ends, kv.shape[0] * 128))
    assert args["s_kv_max"] == kv.shape[0] * 128


@pytest.mark.parametrize(
    "counts,only_decode",
    [((4,) * 6, True), ((4, 1, 2, 4, 3, 1), True), ((4,), True), pytest.param((4,), False, id="mixed-mtp")],
)
def test_glm53_kvaf_decode_non_aligned_pages(counts, only_decode):
    from vllm_ascend.device import device_op

    if not device_op.HAS_TRITON:
        pytest.skip("requires Triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif hasattr(torch, "npu") and torch.npu.is_available():
        device = "npu"
    else:
        pytest.skip("requires Ascend NPU or TRITON_INTERPRET=1")

    # 32768 resident tokens + 3 speculative tokens = 257 pages per request.
    # Four interleaved layers give a 1028-column table with a 4112-byte row.
    batch, rows = len(counts), sum(counts)
    pages = torch.arange(batch * 257, dtype=torch.int32).reshape(batch, 257).flip(0)
    table = (pages[:, :, None] * 4 + torch.arange(4, dtype=torch.int32)).reshape(batch, -1)
    starts = torch.tensor((0, *counts), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    slots = torch.arange(2048, dtype=torch.int32)
    slots[-4:] = torch.tensor([32768, 32895, 32896, -1])
    indices = (slots * 4 + 3).repeat(rows, 1, 1)
    # A padded row has no valid slots.
    indices[-1].fill_(-1)
    q = torch.zeros(rows, 1, 1, device=device)
    kv = torch.empty(table.numel(), 128, 1, dtype=torch.int8, device=device)
    impl = mock.Mock(is_glm53_hybrid=True, scale=1.0, kvaf_hot=(mock.Mock(only_decode=only_decode), 0))
    with (
        # Neither FULL warmup nor a single Decode within a mixed batch should expand pages.
        mock.patch.object(torch.Tensor, "index_select", side_effect=AssertionError("unexpected page table expansion")),
        mock.patch.object(torch.Tensor, "gather", side_effect=AssertionError("unexpected separate page lookup")),
        mock.patch.object(device_op, "map_glm53_slots", wraps=device_op.map_glm53_slots) as resolve,
        mock.patch.object(torch.ops._C_ascend, "npu_glm53_hybrid_sparse_mla", create=True) as op,
    ):
        op.return_value = (q, None, None, None)
        BaseDeviceAdaptor.execute_sparse_flash_attention_process(
            impl,
            q,
            q,
            (kv,),
            indices.to(device),
            mock.Mock(block_size=128, num_prefills=int(not only_decode)),
            starts.to(device)[1:],
            torch.ones(batch, dtype=torch.int32, device=device),
            block_table=table.to(device),
            kvaf_decode=True,
        )
    resolve.assert_called_once()
    args = op.call_args.kwargs
    expected = pages[:, slots[:-2] // 128] * 128 + slots[:-2] % 128
    expected = (expected * 4 + 3).repeat_interleave(torch.tensor(counts), dim=0)
    expected[-1].fill_(-1)
    lengths = torch.full((rows,), 2046, dtype=torch.int32)
    lengths[-1] = 0
    actual = args["sparse_indices"].cpu()
    torch.testing.assert_close(actual[:, :-2], expected)
    assert (actual[:, -2:] == -1).all()
    torch.testing.assert_close(args["topk_length"].cpu(), lengths)
    torch.testing.assert_close(args["seqused_kv"].cpu(), torch.full((batch,), table.numel() * 128, dtype=torch.int32))


@pytest.mark.parametrize("has_triton,kvaf_decode", [(True, False), (False, True)])
def test_glm53_mixed_prefill_and_no_triton_keep_torch_lookup(has_triton, kvaf_decode):
    from vllm_ascend.device import device_op

    # A short Prefill can have as many query rows as an MTP Decode.
    q = torch.zeros(4, 1, 1)
    slots = torch.tensor([127, 128, -1], dtype=torch.int32).repeat(4, 1, 1)
    with (
        mock.patch.object(device_op, "HAS_TRITON", has_triton),
        mock.patch.object(device_op, "map_glm53_slots", create=True) as resolve,
        mock.patch.object(torch.ops._C_ascend, "npu_glm53_hybrid_sparse_mla", create=True) as op,
    ):
        op.return_value = (q, None, None, None)
        BaseDeviceAdaptor.execute_sparse_flash_attention_process(
            mock.Mock(is_glm53_hybrid=True, scale=1.0, kvaf_hot=(mock.Mock(only_decode=False), 0)),
            q,
            q,
            (torch.empty(8, 128, 1, dtype=torch.int8),),
            slots,
            mock.Mock(block_size=128, num_prefills=1),
            torch.tensor([4], dtype=torch.int32),
            torch.tensor([200], dtype=torch.int32),
            block_table=torch.tensor([[7, 3]], dtype=torch.int32),
            kvaf_decode=kvaf_decode,
        )
    resolve.assert_not_called()
    expected = torch.tensor([7 * 128 + 127, 3 * 128, -1], dtype=torch.int32).repeat(4, 1)
    torch.testing.assert_close(op.call_args.kwargs["sparse_indices"], expected)


def test_host_registration_flags_follow_runtime_abi():
    assert BaseDeviceAdaptor.host_register_flags() == 0x10000002
    assert A5DeviceAdaptor.host_register_flags() == 0x2


def test_deepseek_v41_backend_is_device_routed():
    assert BaseDeviceAdaptor.get_dsv41_packed_cache_ops() is None
    with mock.patch.dict("sys.modules", {"vllm_ascend.vllm_ascend_C": mock.Mock()}):
        assert A5DeviceAdaptor.get_dsv41_packed_cache_ops().__name__ == "MixedQuantPackedCacheOps"


@pytest.mark.parametrize("adaptor", [BaseDeviceAdaptor, A5DeviceAdaptor])
@pytest.mark.parametrize("block_table_mode", ["pa", "none", "omitted"])
@pytest.mark.parametrize("contiguous", [False, True])
def test_fia_only_contiguizes_non_pa_inputs(adaptor, block_table_mode, contiguous):
    use_pa = block_table_mode == "pa"
    omit_block_table = block_table_mode == "omitted"
    key = torch.randn(2, 3, 4).transpose(0, 1)
    value = torch.randn_like(key)
    if contiguous:
        key = key.contiguous()
        value = value.contiguous()
    block_table = torch.tensor([[0]], dtype=torch.int32) if use_pa else None
    kwargs = {} if omit_block_table else {"block_table": block_table}
    expected = (object(), object())

    with mock.patch(
        "vllm_ascend.device.device_op.torch_npu.npu_fused_infer_attention_score", return_value=expected
    ) as mock_fia:
        result = adaptor.npu_fused_infer_attention_score(
            query=torch.randn(3, 2, 4),
            key=key,
            value=value,
            attn_metadata=None,
            key_cache=None,
            value_cache=None,
            current_key=key,
            current_value=value,
            num_heads=2,
            num_key_value_heads=2,
            head_size=4,
            scale=0.5,
            is_prefill_no_cache=not use_pa,
            **kwargs,
        )

    assert result is expected
    mock_fia.assert_called_once()
    call_kwargs = mock_fia.call_args.kwargs
    for name, original in (("key", key), ("value", value)):
        actual = call_kwargs[name]
        torch.testing.assert_close(actual, original)
        if use_pa or contiguous:
            assert actual is original
        else:
            assert actual.is_contiguous()
            assert actual.data_ptr() != original.data_ptr()
        if use_pa:
            assert actual.stride() == original.stride()
    assert call_kwargs.get("block_table") is block_table
    assert ("block_table" in call_kwargs) is (not omit_block_table)


def test_reshape_and_cache_makes_scatter_inputs_contiguous():
    key = torch.randn(2, 3, 4).transpose(0, 1)
    value = torch.randn(2, 3, 4).transpose(0, 1)
    slot_mapping = torch.arange(8, dtype=torch.int32)[::2]
    key_cache = object()
    value_cache = object()

    assert not key.is_contiguous()
    assert not value.is_contiguous()
    assert not slot_mapping.is_contiguous()

    with mock.patch("vllm_ascend.device.device_op.torch_npu.npu_scatter_pa_kv_cache") as mock_scatter:
        BaseDeviceAdaptor.reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)

    mock_scatter.assert_called_once()
    call_kwargs = mock_scatter.call_args.kwargs
    assert call_kwargs["key"] is not key
    assert call_kwargs["value"] is not value
    assert call_kwargs["slot_mapping"] is not slot_mapping
    assert call_kwargs["key"].is_contiguous()
    assert call_kwargs["value"].is_contiguous()
    assert call_kwargs["slot_mapping"].is_contiguous()
    torch.testing.assert_close(call_kwargs["key"], key)
    torch.testing.assert_close(call_kwargs["value"], value)
    torch.testing.assert_close(call_kwargs["slot_mapping"], slot_mapping)
    assert call_kwargs["key_cache"] is key_cache
    assert call_kwargs["value_cache"] is value_cache
    assert call_kwargs["cache_mode"] == "Norm"


def test_base_reshape_and_cache_uses_custom_scatter_for_bnsd():
    key = torch.randn(2, 8, 64)
    value = torch.randn_like(key)
    key_cache = torch.empty(4, 8, 128, 64)
    value_cache = torch.empty_like(key_cache)
    slot_mapping = torch.arange(2, dtype=torch.int32)

    with (
        mock.patch.object(
            torch.ops._C_ascend,
            "npu_scatter_pa_kv_cache",
            create=True,
        ) as mock_custom_scatter,
        mock.patch("vllm_ascend.device.device_op.torch_npu.npu_scatter_pa_kv_cache") as mock_public_scatter,
    ):
        BaseDeviceAdaptor.reshape_and_cache(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            use_bnsd=True,
        )

    mock_public_scatter.assert_not_called()
    mock_custom_scatter.assert_called_once()
    assert mock_custom_scatter.call_args.args[2] is key_cache
    assert mock_custom_scatter.call_args.args[3] is value_cache
    assert mock_custom_scatter.call_args.kwargs["cache_mode"] == "Norm"
    assert mock_custom_scatter.call_args.kwargs["scatter_mode"] == "NHSD"


def test_a5_reshape_and_cache_uses_bsnd_view_for_bnsd():
    key = torch.randn(2, 8, 64)
    value = torch.randn_like(key)
    key_cache = torch.empty(4, 8, 128, 64)
    value_cache = torch.empty_like(key_cache)
    slot_mapping = torch.arange(2, dtype=torch.int32)

    with (
        mock.patch.object(
            torch.ops._C_ascend,
            "npu_scatter_pa_kv_cache",
            create=True,
        ) as mock_custom_scatter,
        mock.patch("vllm_ascend.device.device_op.torch_npu.npu_scatter_pa_kv_cache") as mock_public_scatter,
    ):
        A5DeviceAdaptor.reshape_and_cache(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            use_bnsd=True,
        )

    mock_custom_scatter.assert_not_called()
    mock_public_scatter.assert_called_once()
    call_kwargs = mock_public_scatter.call_args.kwargs
    assert call_kwargs["key_cache"].shape == (4, 128, 8, 64)
    assert call_kwargs["value_cache"].shape == (4, 128, 8, 64)
    assert not call_kwargs["key_cache"].is_contiguous()
    assert not call_kwargs["value_cache"].is_contiguous()
    assert call_kwargs["key_cache"].data_ptr() == key_cache.data_ptr()
    assert call_kwargs["value_cache"].data_ptr() == value_cache.data_ptr()


def test_kv_cache_load_makes_seq_lens_contiguous():
    cache_kv_c = object()
    cache_k_pe = object()
    block_table = object()
    context_seq_len_npu = torch.arange(8, dtype=torch.int32)[::2]
    seq_starts = object()
    key = object()
    value = object()

    assert not context_seq_len_npu.is_contiguous()

    with mock.patch("vllm_ascend.device.device_op.torch_npu.npu_gather_pa_kv_cache") as mock_gather:
        BaseDeviceAdaptor.kv_cache_load(
            cache_kv_c,
            cache_k_pe,
            block_table,
            context_seq_len_npu,
            seq_starts,
            key,
            value,
        )

    mock_gather.assert_called_once()
    call_args = mock_gather.call_args.args
    assert call_args[0] is cache_kv_c
    assert call_args[1] is cache_k_pe
    assert call_args[2] is block_table
    assert call_args[3] is not context_seq_len_npu
    assert call_args[3].is_contiguous()
    torch.testing.assert_close(call_args[3], context_seq_len_npu)
    assert mock_gather.call_args.kwargs["seq_offset"] is seq_starts
    assert mock_gather.call_args.kwargs["key"] is key
    assert mock_gather.call_args.kwargs["value"] is value


@pytest.mark.parametrize(
    "shape,dim,indices,value,dtype",
    [
        ((8,), 0, [1, 4, 6], True, torch.bool),
        ((4, 3), 0, [1, 3], -1, torch.int32),
        ((4, 3), 1, [0, 2], 7, torch.int64),
        ((2, 3, 4), -2, [-1, 0], -3.5, torch.float32),
        ((2, 3), 1, [], 9, torch.int64),
        ((5,), 0, [1, 1, 3], 6, torch.int64),
    ],
)
def test_a5_index_fill_matches_torch_index_fill(shape, dim, indices, value, dtype):
    source = torch.arange(math.prod(shape)).reshape(shape)
    source = (source % 2).bool() if dtype is torch.bool else source.to(dtype)
    index = torch.tensor(indices, dtype=torch.int64)
    expected = source.clone().index_fill_(dim, index, value)
    actual_input = source.clone()

    actual = A5DeviceAdaptor.index_fill(actual_input, dim, index, value)

    assert actual is actual_input
    torch.testing.assert_close(actual, expected)


def test_a5_index_fill_uses_scatter():
    tensor = mock.Mock()
    tensor.dim.return_value = 1
    tensor.size.return_value = 8
    tensor.shape = (8,)

    result = A5DeviceAdaptor.index_fill(tensor, 0, torch.tensor([1, 3]), 5)

    assert result is tensor
    tensor.scatter_.assert_called_once()
    tensor.index_fill_.assert_not_called()


@pytest.mark.parametrize("packed_cache", [False, True])
@pytest.mark.parametrize("use_v2", [False, True])
@pytest.mark.parametrize("architecture", ["DeepseekV41ForCausalLM", "DeepseekV41DSparkModel", "DeepseekV3ForCausalLM"])
def test_v41_runner_support_is_hardware_scoped(packed_cache, use_v2, architecture):
    from types import SimpleNamespace

    from vllm_ascend.platform import _validate_model_runner_config

    config = SimpleNamespace(model_config=SimpleNamespace(architecture=architecture), use_v2_model_runner=use_v2)
    with mock.patch("vllm_ascend.platform.get_current_hardware_profile") as profile:
        profile.return_value.supports.return_value = packed_cache
        if packed_cache and not use_v2 and architecture != "DeepseekV3ForCausalLM":
            with pytest.raises(ValueError, match="requires Model Runner V2"):
                _validate_model_runner_config(config)
        else:
            _validate_model_runner_config(config)
