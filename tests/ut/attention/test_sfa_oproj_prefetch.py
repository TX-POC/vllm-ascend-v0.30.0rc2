# SPDX-License-Identifier: Apache-2.0
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch, sentinel

from vllm_ascend.attention import sfa_v1 as sfa


class TestOProjPrefetch(TestCase):
    def setUp(self):
        self.impl = sfa.AscendSFAImpl.__new__(sfa.AscendSFAImpl)
        self.impl.tp_size = 1
        self.impl._is_mtp_layer = self.impl.rl_weight_update_enabled = False
        self.impl.vllm_config = SimpleNamespace(lora_config=None)
        self.scheme = Mock(spec=sfa.AscendW8A8MXFP8DynamicLinearMethod)
        self.weight = Mock()
        self.weight.numel.return_value = 96 * 1024 * 1024
        self.weight.element_size.return_value = 1
        self.impl.o_proj = SimpleNamespace(
            quant_method=SimpleNamespace(quant_method=self.scheme),
            weight=self.weight,
            input_is_parallel=True,
        )
        self.impl._v_up_proj = Mock(return_value=sentinel.projected)
        self.metadata = SimpleNamespace(
            num_actual_tokens=32, num_prefills=0, attn_state=sfa.AscendAttentionState.SpecDecoding
        )
        self.main, self.side = Mock(), Mock()
        self.ctx = SimpleNamespace(is_draft_model=False)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(sfa, "_EXTRA_CTX", self.ctx))
        config = SimpleNamespace(VLLM_ASCEND_ENABLE_OPROJ_PREFETCH=True, VLLM_ASCEND_OPROJ_PREFETCH_MIB=40)
        stack.enter_context(patch.object(sfa, "envs", config))
        self.stream = stack.enter_context(patch.object(sfa, "attention_calculation_stream", return_value=self.side))
        profile = stack.enter_context(patch.object(sfa, "get_current_hardware_profile"))
        profile.return_value.device_adaptor_family = sfa.DeviceAdaptorFamily.FP8_OPTIMIZED
        self.cmo = stack.enter_context(patch.object(sfa.torch_npu, "npu_prefetch", create=True))
        stack.enter_context(patch.object(sfa.torch.npu, "current_stream", return_value=self.main))
        self.switch = stack.enter_context(patch.object(sfa.torch.npu, "stream", return_value=nullcontext()))

    def prepare(self):
        return self.impl._prepare_o_proj_input(sentinel.sfa_output, None, self.metadata)

    def test_spec_decode_overlaps_v_and_quant_before_join(self):
        self.impl._init_oproj_prefetch()
        events = []
        self.side.wait_stream.side_effect = lambda main: events.append("fork")
        self.cmo.side_effect = lambda *args: events.append("prefetch")
        self.impl._v_up_proj.side_effect = lambda x: events.append("v") or sentinel.projected
        self.scheme.prepare_input_for_overlap.side_effect = lambda *args: events.append("quant") or sentinel.prepared
        self.main.wait_stream.side_effect = lambda side: events.append("join")
        self.assertIs(self.prepare(), sentinel.prepared)
        self.assertEqual(events, ["fork", "prefetch", "v", "quant", "join"])
        self.side.wait_stream.assert_called_once_with(self.main)
        self.switch.assert_called_once_with(self.side)
        self.cmo.assert_called_once_with(self.weight, sentinel.sfa_output, 40 * 1024 * 1024, 0)
        self.scheme.prepare_input_for_overlap.assert_called_once_with(self.impl.o_proj, sentinel.projected)
        self.main.wait_stream.assert_called_once_with(self.side)

    def test_configured_limit_is_read_at_initialization(self):
        sfa.envs.VLLM_ASCEND_OPROJ_PREFETCH_MIB = 24
        self.impl._init_oproj_prefetch()
        sfa.envs.VLLM_ASCEND_OPROJ_PREFETCH_MIB = 48
        self.prepare()
        self.cmo.assert_called_once_with(self.weight, sentinel.sfa_output, 24 * 1024 * 1024, 0)

    def test_short_weight_and_unprepared_input_still_join(self):
        self.impl._init_oproj_prefetch()
        self.metadata.attn_state = sfa.AscendAttentionState.DecodeOnly
        self.weight.numel.return_value = 4096
        self.scheme.prepare_input_for_overlap.return_value = None
        self.assertIs(self.prepare(), sentinel.projected)
        self.cmo.assert_called_once_with(self.weight, sentinel.sfa_output, 4096, 0)
        self.main.wait_stream.assert_called_once_with(self.side)

    def test_prefill_draft_and_empty_rows_do_not_fork(self):
        self.impl._init_oproj_prefetch()
        self.metadata.num_prefills = 1
        self.assertIs(self.prepare(), sentinel.projected)
        self.metadata.num_prefills = 0
        self.ctx.is_draft_model = True
        self.assertIs(self.prepare(), sentinel.projected)
        self.ctx.is_draft_model = False
        self.metadata.num_actual_tokens = 0
        self.assertIs(self.prepare(), sentinel.sfa_output)
        self.assertEqual(self.impl._v_up_proj.call_count, 2)
        self.switch.assert_not_called()
        self.scheme.prepare_input_for_overlap.assert_not_called()

    def test_disabled_and_unsupported_paths_do_not_create_stream(self):
        for target, attr, value in (
            (sfa.envs, "VLLM_ASCEND_ENABLE_OPROJ_PREFETCH", False),
            (self.impl, "tp_size", 2),
            (self.impl, "_is_mtp_layer", True),
            (self.impl.o_proj, "input_is_parallel", False),
            (self.impl.o_proj, "quant_method", None),
            (sfa.torch_npu, "npu_prefetch", None),
        ):
            with self.subTest(attr=attr), patch.object(target, attr, value):
                self.impl._init_oproj_prefetch()
                self.assertIs(self.prepare(), sentinel.projected)
        self.stream.assert_not_called()
        self.main.wait_stream.assert_not_called()
