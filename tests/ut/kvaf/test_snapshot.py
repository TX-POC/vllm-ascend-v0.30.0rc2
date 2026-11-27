# SPDX-License-Identifier: Apache-2.0
"""Target DDR page ownership under native prefix reuse."""

import importlib
import unittest
from types import SimpleNamespace as NS

from .test_adapter import load_prefix_module

prefix = load_prefix_module()
DDRSlotPool = importlib.import_module(f"{prefix.__package__}.state").DDRSlotPool
GEOMETRY = (656, 128)


class TestTargetSnapshot(unittest.TestCase):
    def test_recycling_one_member_invalidates_its_entire_binding(self):
        bindings = prefix.NativePrefixBindings(None)
        first = bindings.attach("source", 0, (1, 2, 3))
        second = bindings.attach("source", 1, (4, 5, 6))

        self.assertEqual(bindings.invalidate((2,)), {1, 2, 3})
        self.assertEqual(bindings.retired, {first.binding_id})
        self.assertEqual(set(bindings.entries), {second.binding_id})
        self.assertEqual(bindings.invalidate((1, 3)), set())

        replacement = bindings.attach("replacement", 0, (1, 2, 3))
        self.assertNotEqual(replacement.binding_id, first.binding_id)

    def test_native_hit_selects_only_a_ready_matching_generation(self):
        bindings = prefix.NativePrefixBindings(None)
        first = bindings.attach("a", 0, (1, 2, 3))
        second = bindings.attach("b", 0, (4, 5, 6))
        self.assertIsNone(bindings.select((1, 2, 3)))
        first.ready = second.ready = True
        self.assertEqual(bindings.select((1, 2, 3)), first.binding_id)
        self.assertIsNone(bindings.select((1, 2, 6)))

    def test_native_eviction_and_reset_use_the_same_binding_lifetime(self):
        blocks = [NS(block_id=i, cached=True) for i in range(7)]
        reset_allowed = False

        def evict(block):
            block.cached = False

        def reset():
            if reset_allowed:
                for block in blocks:
                    block.cached = False
            return reset_allowed

        pool = NS(blocks=blocks, _maybe_evict_cached_block=evict, reset_prefix_cache=reset)
        bindings = prefix.NativePrefixBindings(pool)
        first = bindings.attach("a", 0, (1, 2, 3))
        second = bindings.attach("a", 1, (4, 5, 6))
        bindings.install()
        pool._maybe_evict_cached_block(blocks[2])
        self.assertFalse(any(block.cached for block in blocks[1:4]))
        self.assertTrue(all(block.cached for block in blocks[4:]))
        self.assertFalse(pool.reset_prefix_cache())
        self.assertIn(second.binding_id, bindings.entries)
        reset_allowed = True
        self.assertTrue(pool.reset_prefix_cache())
        self.assertEqual(bindings.retired, {first.binding_id, second.binding_id})

    def test_retiring_prefix_preserves_borrowed_target_page(self):
        pool = DDRSlotPool(8)
        keys = list(pool.take(2))
        freed = []
        writer = NS(
            groups=[NS(geometry=GEOMETRY, runtime_key=GEOMETRY)],
            slots={GEOMETRY: pool},
            runtimes={GEOMETRY: NS(batch_free=freed.extend)},
            policy=NS(publish=lambda request_id, end: None),
            requests={"source": [NS(keys=keys, addresses=[101, 102])]},
        )
        store = prefix.RequestSnapshotStore(writer)
        store.retain_pages("source", {0: 10, 1: 11})
        store.borrow_pages("hit", (10,))
        self.assertEqual(writer.requests["hit"][0].keys, [keys[0]])
        self.assertEqual(writer.requests["hit"][0].addresses, [101])

        self.assertEqual(pool.release(keys), [])
        store.release_pages((10, 11))
        self.assertEqual(freed, [keys[1]])
        self.assertEqual(pool.release(writer.requests["hit"][0].keys), [keys[0]])
