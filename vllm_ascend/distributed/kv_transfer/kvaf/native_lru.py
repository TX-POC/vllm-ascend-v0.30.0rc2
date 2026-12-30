# SPDX-License-Identifier: Apache-2.0
"""CPU-only batched feedback for KVIP SlotLRU, owned by the single LRU worker."""

import ctypes
import logging
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .layout import TOPK

logger = logging.getLogger("vllm")


class _Row(ctypes.Structure):
    _fields_ = [
        ("next", ctypes.c_void_p),
        ("previous", ctypes.c_void_p),
        ("head", ctypes.c_void_p),
        ("tail", ctypes.c_void_p),
        ("victims", ctypes.c_void_p),
        ("bitmap", ctypes.c_void_p),
        ("capacity", ctypes.c_int32),
        ("history", ctypes.c_int32),
        ("victim_count", ctypes.c_int32),
        ("words", ctypes.c_int32),
        ("mask_offset", ctypes.c_int32),
        ("consumption", ctypes.c_void_p),
    ]


class NativeLRU:
    """Reuse live KVIP chains. Fall back to SlotLRU for resizing or non-native input."""

    allow_owner_padding = False

    @classmethod
    def create(cls):
        # Compile once per worker at startup. CDLL releases the GIL for the entire
        # frame. The private build directory never needs to be shared across DPs.
        source = Path(__file__).with_suffix(".cpp")
        try:
            with TemporaryDirectory(prefix="kvaf-lru-") as directory:
                library = Path(directory) / "lru.so"
                subprocess.run(
                    ["c++", "-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(library)],
                    check=True,
                )
                return cls(ctypes.CDLL(str(library)).kvaf_commit_lru)
        except (OSError, subprocess.CalledProcessError) as exc:
            logger.warning("KVAF CPU LRU unavailable, using KVIP SlotLRU (%s)", exc)
            return None

    def __init__(self, commit):
        self._commit = commit
        integer, pointer = ctypes.c_int32, ctypes.c_void_p
        self._commit.argtypes = [
            ctypes.POINTER(_Row),
            integer,
            integer,
            pointer,
            pointer,
            integer,
            integer,
            pointer,
            pointer,
            integer,
            pointer,
        ]
        self._commit.restype = ctypes.c_int64
        self.clear()

    def clear(self):
        self.rows = ()
        self._chains = ()
        self.descriptors = self.scratch = self.references = self.resident = None

    def _bind(self, rows, requests):
        descriptors = (_Row * (len(rows) * requests))()
        words = mask_words = 0
        chains, resident = [], []
        for owner, group in enumerate(rows):
            if len(group[0]) != 4:
                return False
            owner_history = group[0][2]
            for index, row in enumerate(group):
                lru, capacity = row[:2]
                if lru is None:
                    resident.append((owner, index))
                    continue
                history = lru.active
                if not 0 < history <= capacity or history != owner_history or row[2:] != (history, history):
                    return False
                arrays = (lru.next, lru.previous, lru.head, lru.tail, lru.slots, lru.bitmap)
                if any(a.dtype != np.int32 or not a.flags.carray for a in arrays):
                    return False
                if min(lru.next.size, lru.previous.size, lru.bitmap.size * 32) < history:
                    return False
                chains.append((lru, history, lru.next))
                # Follow the request's SlotLRU across batch reorders, not its
                # graph row. Releasing the request drops this state with it.
                if not hasattr(lru, "candidate_ema"):
                    lru.candidate_ema = ctypes.c_int32(-1)
                descriptors[owner * requests + index] = _Row(
                    *(a.ctypes.data for a in arrays),
                    capacity,
                    history,
                    min(history, lru.slots.size),
                    lru.bitmap.size,
                    mask_words,
                    ctypes.addressof(lru.candidate_ema),
                )
                words += lru.bitmap.size
            mask_words += (owner_history + 31) // 32
        self.mask_words = mask_words
        self._chains = chains
        self.descriptors = descriptors
        self.references = np.zeros((len(rows), requests), dtype=np.int64)
        self.scratch = np.empty(words, dtype=np.uint32)
        self.resident = resident
        self.rows = rows
        return True

    def commit(self, frames, host, miss_counts=None, stats=None, traffic=False, protect=0, *, masks=None):
        """Estimate the intervening writes using only masks installed for this frame.

        A fixed prefix remains available to callers without a device snapshot.
        Return None before mutating any chain if a reference fallback is needed.
        """
        if not 0 <= protect <= TOPK:
            raise ValueError(f"KVAF candidate protection must be in [0, {TOPK}]")
        if not frames or host.ndim != 3 or host.dtype != np.int32:
            return None
        owners, queries, topk = host.shape
        pitch = queries
        if not host.flags.carray:
            # A bounded V2 D2H can retain padding between owners. Each
            # owner's active queries must still be a dense, aligned prefix.
            row_bytes = topk * host.itemsize
            if (
                not self.allow_owner_padding
                or not host.flags.aligned
                or not host.flags.writeable
                or not row_bytes
                or host.strides[1:] != (row_bytes, host.itemsize)
                or host.strides[0] % row_bytes
                or not queries <= host.strides[0] // row_bytes <= 0x7FFFFFFF
            ):
                return None
            pitch = host.strides[0] // row_bytes
        offsets = frames[0][1]
        requests = len(frames[0][0])
        if owners != len(frames) or not requests or any(len(rows) != requests for rows, _ in frames):
            return None
        if any(item is not offsets and not np.array_equal(item, offsets) for _, item in frames):
            return None
        offsets = np.ascontiguousarray(offsets, dtype=np.int32)
        if (
            offsets.shape != (requests + 1,)
            or offsets[0] != 0
            or offsets[-1] != queries
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError("KVAF query offsets must partition the real queries")
        # A SlotLRU resize can replace next, previous and bitmap together
        # without changing the identity of the frame or its active prefix.
        if (
            len(self.rows) != owners
            or any(prev is not rows for prev, (rows, _) in zip(self.rows, frames))
            or any(lru.active != history or lru.next is not chain for lru, history, chain in self._chains)
        ):
            self.clear()
            if not self._bind(tuple(rows for rows, _ in frames), requests):
                return None
        if miss_counts is not None and any(miss_counts[row] != 0 for row in self.resident):
            raise RuntimeError("KVAF resident row emitted a historical Get")
        pointers = None
        if masks is not None:
            if len(masks) != requests or any(
                m is not None and (m.dtype != np.int32 or not m.flags.c_contiguous or m.size != self.mask_words)
                for m in masks
            ):
                raise ValueError("KVAF installed candidate masks do not match the feedback rows")
            pointers = (ctypes.c_void_p * requests)(*(None if m is None else m.ctypes.data for m in masks))
        accesses = self._commit(
            self.descriptors,
            owners,
            requests,
            offsets.ctypes.data,
            host.ctypes.data,
            pitch,
            topk,
            self.scratch.ctypes.data,
            self.references.ctypes.data,
            protect,
            pointers,
        )
        if accesses < 0:
            raise ValueError("LIDU feedback points outside request HBM slots")
        record = stats is not None and miss_counts is not None
        for group, counts in zip(self.rows, self.references.tolist()):
            for row, count in zip(group, counts):
                lru = row[0]
                if lru is None:
                    continue
                if count or record:
                    lru.unique[0] = count
                if count:
                    lru.version += 1
                lru.hot_snapshot = (lru.slots[0].copy(), lru.bitmap[0].copy())
        if record:
            stats.record(miss_counts[:, :requests], self.references, get_counts=miss_counts[:, -1], ddr_fetch=traffic)
        return accesses if miss_counts is None else (accesses, int(miss_counts[:, -1].sum()))
