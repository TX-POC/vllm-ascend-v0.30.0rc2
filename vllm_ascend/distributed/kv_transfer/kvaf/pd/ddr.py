# SPDX-License-Identifier: Apache-2.0
"""Per-worker DDR capacity shared by the PD Scheduler and Runtime."""

from dataclasses import dataclass, field

from ..adapter import BYTES_PER_GIB, SLOT_ALIGNMENT
from ..layout import BLOCK_SIZE, TOKEN_BYTES
from .config import PDConfig


def slot_geometry(ddr_size_gb):
    """Return the number and aligned size of single-layer C8 slots."""
    payload = BLOCK_SIZE * TOKEN_BYTES
    slot_size = (payload + SLOT_ALIGNMENT - 1) // SLOT_ALIGNMENT * SLOT_ALIGNMENT
    return int(ddr_size_gb * BYTES_PER_GIB) // slot_size, slot_size


@dataclass
class DDRAdmission:
    """Account for logical Target pages, each using one DDR slot per layer."""

    capacity: int
    max_model_len: int
    resident_threshold: int
    direct_push: bool
    used: int = field(default=0, init=False)
    reservations: dict[str, int] = field(default_factory=dict, init=False)

    @classmethod
    def for_decoder(cls, config, backend, cache_groups):
        slots, _ = slot_geometry(backend.ddr_size_gb)
        model = config.model_config
        # PD requires PP=1. HBM interleaving, TP and the draft model never
        # change the number of per-layer DDR directories in a D worker.
        text_config = getattr(model, "hf_text_config", None) or model.hf_config
        layers = getattr(text_config, "num_hidden_layers", None)
        max_pages = (model.max_model_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        concurrent_pages = max_pages * config.scheduler_config.max_num_seqs
        if layers is None:
            # A cache-only config can still prove that even the upper bound
            # including all draft and indexer layers fits without accounting.
            if concurrent_pages * sum(len(group.layer_names) for group in cache_groups) <= slots:
                return None
            raise ValueError("PD DDR admission requires the Target model's num_hidden_layers")
        if type(layers) is not int or layers < 1:
            raise ValueError("PD DDR admission requires a positive Target layer count")
        if slots < layers:
            raise ValueError("DDR budget cannot hold one page per Target layer")
        capacity = slots // layers
        if capacity >= concurrent_pages:
            return None
        direct = bool(backend.resident_threshold and PDConfig.from_vllm(config).optimize_resident_direct_push)
        return cls(capacity, model.max_model_len, backend.resident_threshold, direct)

    def _pages(self, request):
        prompt = request.num_prompt_tokens
        length = min(prompt + request.max_tokens, self.max_model_len)
        if length <= self.resident_threshold:
            # Without direct Push, CPU Pull still stages full prompt pages
            # for the HBM seed. Resident Decode never archives new pages.
            return 0 if self.direct_push else prompt // BLOCK_SIZE
        # Pull, Decode Put and replay only publish complete, confirmed pages.
        # Unconfirmed MTP rows remain in ABC. If a preempted prompt has any
        # complete pages, KVTransfer._prepare_put reserves its last page too.
        pages = length // BLOCK_SIZE
        if prompt >= BLOCK_SIZE:
            pages = max(pages, (prompt + BLOCK_SIZE - 1) // BLOCK_SIZE)
        return pages

    def probe(self, request):
        """Check without charging. Native block allocation can still fail."""
        if request.request_id in self.reservations:
            return 0
        pages = self._pages(request)
        if pages > self.capacity:
            raise ValueError(f"PD request needs {pages} Target DDR pages; pool has {self.capacity}")
        return pages if self.used + pages <= self.capacity else None

    def retain(self, request_id, pages):
        self.reservations[request_id] = pages
        self.used += pages

    def release(self, request_id):
        self.used -= self.reservations.pop(request_id, 0)
