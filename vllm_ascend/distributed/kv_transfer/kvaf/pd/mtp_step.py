# SPDX-License-Identifier: Apache-2.0
"""Fixed-width MTP inputs and verification indices for asynchronous PD Decode."""

from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from .runner import PDKVModelRunner


class UniformMTPStep:
    """Share read-only row indices across steps. Token values always belong to the current step."""

    def __init__(self, max_reqs: int, drafts: int, device: torch.device):
        self.drafts = drafts
        self.width = drafts + 1
        self.ends = np.arange(1, max_reqs + 1, dtype=np.int64) * self.width

        # Match NPUModelRunner._calc_spec_decode_metadata. Scheduled offsets
        # use NumPy's default int64 cumsum, sampling offsets use int32.
        rows = np.arange(1, max_reqs + 1, dtype=np.int32)
        logits = np.arange(max_reqs * self.width, dtype=np.int64)
        targets = logits.reshape(max_reqs, self.width)[:, :-1].astype(np.int32).ravel()
        self.logits = torch.from_numpy(logits).to(device)
        self.targets = torch.from_numpy(targets).to(device)
        self.draft_slots = torch.from_numpy(targets + 1).to(device)
        self.bonus = torch.from_numpy(rows * self.width - 1).to(device)
        self.cu_drafts = torch.from_numpy(rows * drafts).to(device)
        self.cu_sampled = torch.from_numpy(rows * self.width).to(device)

    def try_pack_inputs(
        self,
        runner: "PDKVModelRunner",
        scheduler_output: "SchedulerOutput",
        num_reqs: int,
        total_tokens: int,
        cu_tokens: np.ndarray,
    ) -> bool:
        """Replace the two indexed scatters only for an unchanged, full-width batch."""
        batch = runner.input_batch
        sampled = batch.prev_sampled_token_ids
        drafts = runner._draft_token_ids
        scheduled = scheduler_output.scheduled_spec_decode_tokens
        if (
            not scheduled
            or runner._pp_recv_work is not None
            or runner.enable_prompt_embeds
            or sampled is None
            or not isinstance(drafts, torch.Tensor)
            or sampled.dtype != runner.input_ids.gpu.dtype
            or sampled.shape != (num_reqs, 1)
            or drafts.shape != (num_reqs, self.drafts)
            or runner.prev_num_spec_tokens != self.drafts
            or total_tokens != num_reqs * self.width
            or not np.array_equal(cu_tokens, self.ends[:num_reqs])
            or not np.array_equal(runner.prev_positions.np[:num_reqs], runner.arange_np[:num_reqs])
            or any(len(scheduled.get(req, ())) != self.drafts for req in batch.req_ids)
        ):
            return False

        # prev_sampled_token_ids already selects the last accepted token.
        # The leading column is followed by this row's K proposals, even if
        # the previous verification rejected some or all of its drafts.
        output = runner.input_ids.gpu[:total_tokens].view(num_reqs, self.width)
        torch.cat((sampled, drafts.to(torch.int32)), dim=1, out=output)
        return True

    def metadata(
        self, input_ids: torch.Tensor, num_drafts: np.ndarray, cu_tokens: np.ndarray
    ) -> SpecDecodeMetadata | None:
        # Validate independently of input packing. Native preparation may
        # have reordered requests, but the verification indices address
        # only the final rows, never the previous step's request order.
        n = len(num_drafts)
        if (
            not n
            or num_drafts.shape != cu_tokens.shape
            or num_drafts.dtype != np.int32
            or cu_tokens.dtype != self.ends.dtype
            or not np.all(num_drafts == self.drafts)
            or not np.array_equal(cu_tokens, self.ends[:n])
        ):
            return None
        count = n * self.drafts
        return SpecDecodeMetadata(
            draft_token_ids=input_ids[self.draft_slots[:count]],
            num_draft_tokens=num_drafts.tolist(),
            cu_num_draft_tokens=self.cu_drafts[:n],
            cu_num_sampled_tokens=self.cu_sampled[:n],
            target_logits_indices=self.targets[:count],
            bonus_logits_indices=self.bonus[:n],
            logits_indices=self.logits[: n * self.width],
        )
