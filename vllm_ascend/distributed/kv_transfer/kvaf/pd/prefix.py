# SPDX-License-Identifier: Apache-2.0
"""Publish P-local prefix blocks only after native execution and PD send drain."""

import json

from .layout import BLOCK_SIZE


class ProducerPrefixCache:
    def __init__(self, manager, requires_draft):
        self._manager = manager
        self._requires_draft = requires_draft
        self._get_computed_blocks = manager.get_computed_blocks
        self._cache_blocks = manager.coordinator.cache_blocks
        self._pending = {}
        # Native allocation publishes optimistically. For P, only the existing
        # send-complete callback can confirm all cache planes are initialized.
        manager.coordinator.cache_blocks = self._defer_cache_blocks
        manager.get_computed_blocks = self._get_reusable_blocks

    @staticmethod
    def _defer_cache_blocks(request, num_computed_tokens):
        pass

    def on_new_request(self, request):
        params = request.kv_transfer_params
        if request.resumable or not params or not params.get("do_remote_decode"):
            request.skip_reading_prefix_cache = True
            return
        # Preserve the client's cache isolation and separate drafts from
        # requests that may legitimately skip writing MTP KV near the limit.
        request.cache_salt = json.dumps(("kvaf-pd", self._requires_draft(request), request.cache_salt))
        request.block_hashes.clear()
        request.update_block_hashes()

    def _get_reusable_blocks(self, request):
        blocks, tokens, boundary = self._get_computed_blocks(request)
        if tokens and self._requires_draft(request):
            # MTP at position i uses token i+1. Keep only the blocks for
            # which the following prompt token is also covered by a hash hit.
            tokens = max(0, (tokens - 1) // BLOCK_SIZE * BLOCK_SIZE)
            blocks = self._manager.truncate_computed_blocks(blocks, tokens)
            boundary = 0
        return blocks, tokens, boundary

    def retain_finished(self, request):
        if not request.resumable and not request.num_preemptions:
            self._pending[request.request_id] = request

    def finish_sending(self, request_ids):
        for request_id in request_ids or ():
            request = self._pending.pop(request_id, None)
            if request is not None:
                # The final MTP position can depend on P's sampled token.
                # Publish only full blocks whose data depends on the prompt.
                tokens = request.num_prompt_tokens - int(self._requires_draft(request))
                if tokens >= BLOCK_SIZE:
                    self._cache_blocks(request, tokens // BLOCK_SIZE * BLOCK_SIZE)
