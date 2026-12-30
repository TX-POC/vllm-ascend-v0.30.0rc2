# SPDX-License-Identifier: Apache-2.0
"""Replay the fixed-width GLM MTP recurrence after the eager first proposal."""

import logging
from functools import partial

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.spec_decode.llm_base_proposer import DraftGraphRun

logger = logging.getLogger("vllm")


class MTPGraph:
    """Capture only the single-query substeps of a native batched MTP launch."""

    @classmethod
    def create(cls, drafter):
        runner = drafter.runner
        launch = drafter.prepare_draft_steps
        config = drafter.vllm_config
        if (
            launch.drafts < 2
            or not runner._use_aclgraph()
            or config.compilation_config.cudagraph_mode.decode_mode() != CUDAGraphMode.FULL
            or config.parallel_config.tensor_parallel_size != 1
            or config.lora_config is not None
            or runner.dynamic_eplb
            or runner.pd_config.diagnostics_requests
            or drafter._enable_probabilistic_draft_probs
            or drafter.supports_mm_inputs
            or launch.primary.get_metadata_builder().nope
            or len(launch.primary.layer_names) != 1
        ):
            logger.info("KVAF PD MTP multistep graph unsupported for this configuration, keeping eager drafting")
            return None
        impl = runner.compilation_config.static_forward_context[launch.primary.layer_names[0]].impl
        if type(impl) is not AscendSFAImpl or getattr(impl, "kvaf_hot", None) is not None:
            logger.info("KVAF PD MTP multistep graph requires a native HBM draft layer, keeping eager drafting")
            return None
        return cls(drafter, impl)

    def __init__(self, drafter, impl):
        self.drafter = drafter
        self.launch = drafter.prepare_draft_steps
        self.width = self.launch.drafts + 1
        self.topk = impl.topk_indices_buffer if drafter._share_mtp_indices else None
        self.wrapper = ACLGraphWrapper(self._run, drafter.vllm_config, CUDAGraphMode.FULL, use_eagle=True)
        self.descriptors = {}
        self.warmed = set()
        self.logged = False

        # All buckets share these buffers on the current draft stream. The
        # first step uses the native buffers, including the compacted TopK.
        rows = drafter.runner.max_num_reqs
        table = drafter.runner.input_batch.block_table[drafter.kv_cache_gid].get_device_tensor()
        self.table = torch.empty_like(table[:rows])
        self.lengths = torch.empty_like(drafter.seq_lens_group[1][:rows])
        self.last = torch.empty(rows, dtype=torch.long, device=drafter.device)
        self.positions = torch.empty(rows * self.width, dtype=torch.long, device=drafter.device)
        self.ids = torch.empty(rows, dtype=torch.long, device=drafter.device)
        self.hidden = torch.empty_like(drafter.hidden_states[:rows])

    def supports(self, desc, mode):
        rows, remainder = divmod(desc.num_tokens, self.width)
        return (
            mode == CUDAGraphMode.FULL
            and desc.uniform
            and not remainder
            and desc.num_reqs in (None, rows)
            and 0 < rows <= len(self.ids)
        )

    def dummy(self, desc, tokens, mode):
        if tokens != desc.num_tokens or (mode == CUDAGraphMode.FULL and desc not in self.warmed):
            return None
        # Crossing the model limit masks every draft write in _build_steps.
        # A zero page in the dummy table is safe to read, never to modify.
        self.last.fill_(self.launch.limit - 1)
        self.positions.zero_()
        self.lengths.fill_(1)
        self.table.zero_()
        return DraftGraphRun(partial(self._execute, desc, mode, True))

    def prepare(self, common, rows, tokens, last_positions):
        desc = self.descriptors.get(tokens)
        if desc is None or rows * self.width != tokens:
            return None
        entry = self.wrapper.concrete_aclgraph_entries.get(desc)
        policy = self.drafter.runner.kvaf_cache_state.policy
        if (
            entry is None
            or entry.aclgraph is None
            or policy.replay_ends
            or common.block_table_tensor[:rows].shape != self.table[:rows].shape
            or common.positions.numel() < tokens
        ):
            return None
        # Stage on the draft stream after step zero, preserving first-launch
        # latency and using this proposal's rejection-corrected lengths.
        return DraftGraphRun(partial(self._replay, desc, common, last_positions))

    def _replay(self, desc, common, last_positions, ids, hidden):
        tokens = desc.num_tokens
        rows = tokens // self.width
        self.last[:rows].copy_(last_positions)
        self.positions[:tokens].copy_(common.positions[:tokens])
        self.lengths[:rows].copy_(common.seq_lens[:rows])
        self.table[:rows].copy_(common.block_table_tensor[:rows])
        return self._execute(desc, CUDAGraphMode.FULL, False, ids, hidden)

    def _execute(self, desc, mode, dummy, ids, hidden):
        rows = desc.num_tokens // self.width
        self.ids[:rows].copy_(ids)
        self.hidden[:rows].copy_(hidden.view(rows, -1))
        if dummy and self.topk is not None:
            # Eager dummy step zero has no attention metadata.
            self.topk[: desc.num_tokens].zero_()

        ctx = get_forward_context()
        previous = ctx.cudagraph_runtime_mode, ctx.batch_descriptor, ctx.attn_metadata, ctx.capturing
        ctx.cudagraph_runtime_mode, ctx.batch_descriptor = mode, desc
        try:
            if dummy:
                self.wrapper.capture_stream = torch.npu.current_stream()
            result = self.wrapper(rows, desc.num_tokens)
        finally:
            self.wrapper.capture_stream = None
            ctx.cudagraph_runtime_mode, ctx.batch_descriptor, ctx.attn_metadata, ctx.capturing = previous
        if dummy and mode == CUDAGraphMode.NONE:
            self.warmed.add(desc)
        elif dummy:
            self.descriptors[desc.num_tokens] = desc
            logger.info("KVAF PD MTP graph captured rows=%d steps=%d", rows, self.launch.drafts - 1)
        elif not self.logged:
            logger.info("KVAF PD MTP graph replay rows=%d steps=%d", rows, self.launch.drafts - 1)
            self.logged = True
        # The next Target replay may reuse this graph pool before the
        # scheduler has consumed the proposed ids.
        return result.to(dtype=ids.dtype, copy=True)

    def _run(self, rows, tokens):
        # The GLM RoPE/SFA builders read device lengths. A host placeholder
        # prevents their optional fallback D2H during capture. No host
        # sequence-length dependent backend (e.g. NoPE) is admitted here.
        host = torch.ones(rows, dtype=torch.int32, device="cpu")
        common = AscendCommonAttentionMetadata(
            query_start_loc=self.launch.starts[: rows + 1],
            query_start_loc_cpu=self.launch.starts_cpu[: rows + 1],
            seq_lens=self.lengths[:rows],
            seq_lens_cpu=host,
            _seq_lens_cpu=host,
            seq_lens_cpu_upper_bound=host,
            num_reqs=rows,
            num_actual_tokens=rows,
            num_input_tokens=tokens,
            max_query_len=1,
            max_seq_len=self.launch.limit,
            block_table_tensor=self.table[:rows],
            slot_mapping=self.drafter.slot_mapping_group[1],
            positions=self.positions[:tokens],
            attn_state=AscendAttentionState.SpecDecoding,
        )
        metadata = [None]
        positions = self.launch._build_steps(self.drafter, common, rows, tokens, self.last[:rows], metadata, None)
        return self.drafter._run_followup_steps(self.ids[:rows], self.hidden[:rows], rows, tokens, metadata, positions)
