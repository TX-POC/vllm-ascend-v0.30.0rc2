# SPDX-License-Identifier: Apache-2.0
"""Batch the independent inputs of eager GLM MTP forwards on a PD consumer."""

from functools import partial

import torch
from vllm.v1.spec_decode.utils import PADDING_SLOT_ID

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.spec_decode.eagle_proposer import AscendEagleProposer


class BatchedMTPLaunch:
    """Keep only static geometry between proposals. Step zero is always native."""

    def __init__(self, drafter: AscendEagleProposer, *, pipeline: bool = False):
        if (
            type(drafter) is not AscendEagleProposer
            or drafter.method != "mtp"
            or drafter.use_cuda_graph
            or drafter.parallel_drafting
            or drafter.needs_extra_input_slots
            or drafter.uses_mrope
            or drafter.has_gdn
            or drafter.use_compress
            or drafter.sliding_window is not None
            or getattr(drafter.runner, "dcp_manager", None) is not None
            or getattr(drafter.runner, "sparse_kv_offload_enabled", False)
            or getattr(drafter, "constant_draft_positions", False)
            or drafter.max_model_len != drafter.vllm_config.model_config.max_model_len
        ):
            raise ValueError("optimize_mtp_launch requires native eager GLM MTP with matching position limits")

        self.primary = drafter._get_primary_draft_attn_group()
        self.indexers = tuple(group for group in drafter.draft_attn_groups if group is not self.primary)
        if type(self.primary.get_metadata_builder()) is not AscendSFAMetadataBuilder or any(
            type(group.get_metadata_builder()) is not AscendSFAIndexerMetadataBuilder
            or not drafter._is_cache_only_draft_attn_group(group)
            for group in self.indexers
        ):
            raise ValueError("optimize_mtp_launch requires one SFA draft group and optional cache-only indexers")

        self.pipeline = pipeline
        self.drafts = drafter.speculative_config.num_speculative_tokens
        self.limit = drafter.max_model_len
        self.offsets_cpu = torch.arange(1, self.drafts, dtype=torch.int32, device="cpu")[:, None]
        self.offsets = self.offsets_cpu.to(drafter.device)
        # All later substeps have one query per request. Builders only read
        # these boundaries, unlike the mutable slots used as indexer keys.
        boundaries = drafter.vllm_config.scheduler_config.max_num_seqs + 1
        self.starts = drafter.arange[:boundaries].to(torch.int32)
        self.starts_cpu = torch.from_numpy(drafter.token_arange_np[:boundaries])

    def _lengths(self, base, offsets):
        # Native recurrence: add one, reset to one on overflow, then keep
        # counting. A host upper bound can already exceed the model limit.
        lengths = base.clamp_max(self.limit) + offsets
        return torch.where(lengths > self.limit, lengths - self.limit, lengths)

    def __call__(self, drafter, common, rows, input_tokens, last_positions, metadata):
        runner = drafter.runner
        policy = runner.kvaf_cache_state.policy
        stats = None
        if policy.replay_rows:
            stats = runner._pd_mtp_stats
            if not runner.pd_config.optimize_mtp_replay_launch:
                if stats is not None:
                    stats.replay_result = "disabled"
                return None
            order = policy.take_mtp_replay_rows()
            if order is None:
                if stats is not None:
                    stats.replay_result = "target"
                return None
            if len(order) != rows or order != tuple(runner.input_batch.req_ids):
                if stats is not None:
                    stats.replay_result = "rows"
                return None
        if (
            runner.with_prefill
            or not policy.only_decode
            or common.attn_state != AscendAttentionState.SpecDecoding
            or drafter.num_speculative_tokens != self.drafts
            or common.num_actual_tokens != rows * (self.drafts + 1)
            or common.max_query_len != self.drafts + 1
            or common.num_reqs != rows
            or not 0 < rows < self.starts.numel()
            or last_positions.shape != (rows,)
        ):
            if stats is not None:
                stats.replay_result = "shape"
            return None

        graph = getattr(runner, "_pd_mtp_graph", None)
        if graph is not None and not policy.replay_rows:
            plan = graph.prepare(common, rows, input_tokens, last_positions)
            if plan is not None:
                return plan

        # Step zero owns its own mappings and lengths. Keep the corrected
        # inputs local to this proposal until its first forward is enqueued.
        # Without a host length mirror the RoPE builder may synchronously
        # read device lengths, which would then wait on that entire forward.
        if self.pipeline and (
            common._seq_lens_cpu is not None
            or common.seq_lens_cpu is not None
            or self.primary.get_metadata_builder().nope
        ):
            return partial(self._build_steps, drafter, common, rows, input_tokens, last_positions, metadata, stats)
        return self._build_steps(drafter, common, rows, input_tokens, last_positions, metadata, stats)

    def _build_steps(self, drafter, common, rows, input_tokens, last_positions, metadata, stats):
        # Native step zero keeps all verifier rows. Both inputs below already
        # reflect rejection sampling, including rejected replay placeholders.
        # Look up each subsequent position even when a step crosses a page.
        positions = last_positions + self.offsets
        invalid = positions >= self.limit
        positions.masked_fill_(invalid, 0)
        size = drafter.block_size
        pages = common.block_table_tensor[:rows].gather(1, (positions // size).t())
        slots = torch.add(positions % size, pages.t(), alpha=size)
        slots.masked_fill_(invalid, PADDING_SLOT_ID)
        lengths = self._lengths(common.seq_lens, self.offsets)

        # Keep native DP padding beyond the active rows, without cloning
        # the entire runner position buffer for every one-token forward.
        padded = common.positions[:input_tokens].expand(self.drafts - 1, -1).clone()
        padded[:, :rows].copy_(positions)
        host_lengths = {}
        for field in ("seq_lens_cpu", "_seq_lens_cpu"):
            base = getattr(common, field)
            if base is not None:
                host_lengths[field] = self._lengths(base, self.offsets_cpu)

        for i in range(self.drafts - 1):
            step = i + 1
            view = drafter.shallow_copy_metadata(common)
            view.num_actual_tokens = rows
            view.max_query_len = view.decode_token_per_req = 1
            view.graph_pad_size = -1
            view.query_start_loc = self.starts[: rows + 1]
            view.query_start_loc_cpu = self.starts_cpu[: rows + 1]
            view.positions = padded[i]
            view.seq_lens = lengths[i]
            for field, values in host_lengths.items():
                setattr(view, field, values[i])
            if common.num_computed_tokens_cpu is not None:
                view.num_computed_tokens_cpu = common.num_computed_tokens_cpu + step
            view.slot_mapping = drafter.slot_mapping_group[step]
            view.slot_mapping[:rows].copy_(slots[i])
            view.slot_mapping[rows:].fill_(PADDING_SLOT_ID)
            primary = self.primary.get_metadata_builder().build_for_drafting(view, step)
            metadata.append(
                drafter._build_cache_only_group_next_step_attn_metadata(
                    view, step, input_tokens, self.primary, primary, self.indexers
                )
            )
        if stats is not None:
            stats.replay_result = "batched"
        if drafter.runner.pd_diagnostics:
            drafter.runner.pd_diagnostics.emit("MTP_BATCHED_LAUNCH", "first", rows=rows, drafts=self.drafts)
        return positions
