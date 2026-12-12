# SPDX-License-Identifier: Apache-2.0
"""Worker-local HBM copies of immutable, published Target pages."""

from collections import OrderedDict, deque


def page_runs(pages):
    """Yield (logical offset, physical start, length) in pages, coalescing adjacent slots."""
    start = 0
    while start < len(pages):
        end = start + 1
        while end < len(pages) and pages[end] == pages[start] + end - start:
            end += 1
        yield start, pages[start], end - start
        start = end


class PrefillPageCache:
    """A fixed slice of the existing Target pool, outside Decode admission.

    The first Target group's live DDR key identifies one immutable page across
    all groups. Borrowers share that key. The DDR allocator invalidates the
    copy before reusing a key, even for packed Put and preempted requests.
    No extra DDR reference is held, and an HBM eviction never invalidates APC.
    Only the model thread changes this directory, in compute-stream order.
    """

    def __init__(self, first_page: int, capacity: int):
        if first_page < 1 or capacity < 1:
            raise ValueError("Prefill pages must exclude the padding page")
        self.capacity = capacity
        self._free = deque(range(first_page, first_page + capacity))
        self._lru: OrderedDict[int, int] = OrderedDict()

    def discard(self, keys):
        for key in keys:
            page = self._lru.pop(key, None)
            if page is not None:
                self._free.append(page)

    def acquire(self, keys):
        """Return physical pages and logical [start, stop) runs requiring a fill.

        The caller fills new entries before consumption. Touch every hit
        first so an early miss cannot evict a later hit in this same lookup.
        """
        if len(keys) > self.capacity:
            raise ValueError("Requested prefix exceeds its HBM budget")
        for key in keys:
            if key in self._lru:
                self._lru.move_to_end(key)
        pages, missing = [], []
        for i, key in enumerate(keys):
            page = self._lru.get(key)
            if page is None:
                page = self._free.popleft() if self._free else self._lru.popitem(last=False)[1]
                self._lru[key] = page
                if missing and missing[-1][1] == i:
                    missing[-1] = (missing[-1][0], i + 1)
                else:
                    missing.append((i, i + 1))
            pages.append(page)
        return pages, missing
