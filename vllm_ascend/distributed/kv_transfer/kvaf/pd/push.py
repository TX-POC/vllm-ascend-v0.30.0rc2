# SPDX-License-Identifier: Apache-2.0
"""Metadata and bounded WRITE batches for the PD HBM path."""

from dataclasses import dataclass, field
from threading import Lock

HBM_PUSH_PROTOCOL = "hbm_write_v1"
PUSH_IN_FLIGHT = 2
PUSH_BATCH_BYTES = 8 * 1024 * 1024


@dataclass
class PushReceive:
    lock: Lock = field(default_factory=Lock)
    granted: bool = False
    outcome: str | None = None


@dataclass
class PushTarget:
    owner: object
    layers: tuple[str, ...]
    lock: Lock = field(default_factory=Lock)
    ticket: dict | None = None


def write_batches(sources, destinations, lengths):
    """Keep write submissions within the bytes reserved by one D credit."""
    first, size = 0, 0
    for i, length in enumerate(lengths):
        if not 0 < length <= PUSH_BATCH_BYTES:
            raise ValueError("HBM WRITE span exceeds the admission batch budget")
        if size + length > PUSH_BATCH_BYTES:
            yield sources[first:i], destinations[first:i], lengths[first:i]
            first, size = i, 0
        size += length
    if size:
        yield sources[first:], destinations[first:], lengths[first:]
