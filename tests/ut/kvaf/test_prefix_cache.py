# SPDX-License-Identifier: Apache-2.0
"""Host checks for native prefix binding, admission and TP acknowledgements."""

import importlib
import logging
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

package = ModuleType("kvaf_catalog_under_test")
package.__path__ = [str(Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/kvaf")]
sys.modules[package.__name__] = package


def load_connector():
    class Base:
        def __init__(self, config, role, cache):
            self._kv_cache_manager = None

        def bind_kv_cache_manager(self, manager):
            self._kv_cache_manager = manager

        def _get_connector_metadata(self):
            return self._connector_metadata

    base = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.base")
    base.KVConnectorBase_V1 = Base
    for name in ("KVConnectorHandshakeMetadata", "KVConnectorMetadata", "KVConnectorWorkerMetadata", "SupportsHMA"):
        setattr(base, name, type(name, (), {}))
    logger = ModuleType("vllm.logger")
    logger.init_logger = logging.getLogger
    with patch.dict(sys.modules, {base.__name__: base, logger.__name__: logger}):
        return importlib.import_module(f"{package.__name__}.prefix_cache")


connector = catalog = load_connector()
GEOMETRY = (4, 128)


def capacity(slots=20):
    return catalog.Capacity(128, {GEOMETRY: slots}, {GEOMETRY: 1})


def request(name="a", tokens=512, computed=512, in_flight=0):
    return NS(
        request_id=name,
        num_prompt_tokens=tokens,
        num_tokens=tokens + 1,
        max_tokens=128,
        num_computed_tokens=computed,
        num_in_flight_tokens=in_flight,
        block_hashes=tuple(f"h{i}" for i in range(tokens // 128)),
    )


class TestNativeConnector(unittest.TestCase):
    def setUp(self):
        config = NS(
            parallel_config=NS(tensor_parallel_size=2),
            model_config=NS(max_model_len=4096),
            speculative_config=None,
        )
        self.connector = connector.KVAFConnector(config, None, None)
        self.blocks = [NS(block_id=i, block_hash=None, is_null=False) for i in range(13)]
        self.block_tables = {
            "a": (self.blocks[1:5], self.blocks[5:9], self.blocks[9:13]),
        }
        self.hit = ((), (), ())
        self.evicted = []
        self.free_blocks = []
        pool = NS(
            blocks=self.blocks,
            _maybe_evict_cached_block=self.evict,
            reset_prefix_cache=lambda: True,
            free_block_queue=NS(get_all_free_blocks=lambda: self.free_blocks),
        )
        coordinator = NS(
            single_type_managers=[NS(enable_caching=True, block_size=128)] * 3,
            get_blocks=self.block_tables.__getitem__,
            cache_blocks=self.cache_blocks,
        )
        self.manager = NS(
            enable_caching=True,
            block_pool=pool,
            coordinator=coordinator,
            get_computed_blocks=lambda req: (NS(blocks=self.hit), len(self.hit[0]) * 128, 0),
            truncate_computed_blocks=lambda blocks, count: NS(
                blocks=tuple(group[: count // 128] for group in blocks.blocks)
            ),
            evict_blocks=lambda ids: [pool._maybe_evict_cached_block(self.blocks[i]) for i in ids],
        )
        self.connector.bind_kv_cache_manager(self.manager)
        self.set_capacity(20)

    def set_capacity(self, slots):
        handshake = connector.ArchiveHandshake(capacity(slots))
        self.connector.set_xfer_handshake_metadata({0: handshake, 1: handshake})

    def evict(self, block):
        if block.block_hash is not None:
            self.evicted.append(block.block_id)
            block.block_hash = None
            return True
        return False

    def cache_blocks(self, req, tokens):
        for group_id, group in enumerate(self.block_tables[req.request_id]):
            for page, block in enumerate(group[: tokens // 128]):
                block.block_hash = (group_id, page)

    def schedule(self, req, computed=0):
        result = self.manager.get_computed_blocks(req)
        self.assertEqual(result[1], computed)
        self.assertEqual(self.connector.get_num_new_matched_tokens(req, computed), (0, False))
        self.assertTrue(self.connector.admit_target_ddr(req))
        return result[0]

    def worker_ack(self, **kwargs):
        self.connector.update_connector_output(NS(kv_connector_worker_meta=connector.ArchiveWorkerMetadata(**kwargs)))

    def step(self, scheduled=(), preempted=()):
        return self.connector.build_connector_meta(
            NS(num_scheduled_tokens=dict.fromkeys(scheduled, 128), preempted_req_ids=set(preempted))
        )

    def publish_source(self):
        source = request()
        self.schedule(source)
        self.manager.coordinator.cache_blocks(source, 512)
        self.connector.update_state_after_alloc(source, None, 0)
        jobs = self.step(("a",))
        pages = jobs.retain_after["a"]
        self.assertEqual(list(pages), [0, 1, 2, 3])
        self.assertEqual(jobs.retain_before, {})
        return source, pages

    def test_native_lookup_waits_for_all_target_workers_and_borrows_only_native_hits(self):
        source, pages = self.publish_source()
        self.hit = tuple(group[:3] for group in self.block_tables["a"])
        borrower = request("b")
        self.worker_ack(ready={binding: {0} for binding in pages.values()})
        self.assertEqual(self.manager.get_computed_blocks(borrower)[1], 0)
        self.worker_ack(ready={binding: {1} for binding in pages.values()})
        self.schedule(borrower, 384)
        self.block_tables["b"] = self.hit
        self.manager.coordinator.cache_blocks(borrower, 384)
        self.connector.update_state_after_alloc(borrower, None, 0)
        jobs = self.step(("b",))
        self.assertEqual(jobs.borrow, {"b": tuple(pages[i] for i in range(3))})
        self.assertEqual(jobs.retain_after, {})

        self.assertEqual(self.connector.request_finished_all_groups(source, ()), (False, None))
        self.assertEqual(self.step().drop, ("a",))
        self.assertEqual(self.evicted, [])
        self.worker_ack(dropped={"a": {0, 1}})
        self.assertEqual(self.manager.get_computed_blocks(borrower)[1], 384)

    def test_native_reuse_invalidates_siblings_and_accounts_until_all_workers_release(self):
        source, pages = self.publish_source()
        self.worker_ack(ready={binding: {0, 1} for binding in pages.values()})
        self.connector.request_finished_all_groups(source, ())
        self.step()
        self.worker_ack(dropped={"a": {0, 1}})
        self.manager.block_pool._maybe_evict_cached_block(self.blocks[5])
        self.assertEqual(set(self.evicted), {1, 5, 9})
        self.assertEqual(self.step().evict, (pages[0],))
        self.worker_ack(evicted={pages[0]: {0}})
        self.assertEqual(self.connector._usage_pages("b", 0, ()), 4)
        self.worker_ack(evicted={pages[0]: {1}})
        self.assertEqual(self.connector._usage_pages("b", 0, ()), 3)

    def test_ddr_pressure_evicts_native_free_blocks_in_pool_order(self):
        self.set_capacity(9)
        source, pages = self.publish_source()
        self.worker_ack(ready={binding: {0, 1} for binding in pages.values()})
        self.connector.request_finished_all_groups(source, ())
        self.step()
        self.worker_ack(dropped={"a": {0, 1}})
        self.free_blocks.extend((self.blocks[10], self.blocks[9]))
        self.assertFalse(self.connector.admit_target_ddr(request("b")))
        jobs = self.step()
        self.assertEqual(jobs.evict, (pages[0], pages[1]))
        self.assertEqual(self.evicted[2], 10)
        self.worker_ack(evicted={binding: {0, 1} for binding in jobs.evict})
        self.assertTrue(self.connector.admit_target_ddr(request("b")))

    def test_worker_acknowledges_publish_after_forward_and_borrows_before_eviction(self):
        _, pages = self.publish_source()
        config = NS(
            parallel_config=NS(tensor_parallel_size=2),
            model_config=NS(max_model_len=4096),
            speculative_config=None,
        )
        worker = connector.KVAFConnector(config, None, None)
        calls = []
        worker.bind_archive(
            NS(
                retain_pages=lambda req, mapping: calls.append(("retain", req, dict(mapping))) or tuple(mapping),
                borrow_pages=lambda req, ids: calls.append(("borrow", req, ids)),
                release_pages=lambda ids: calls.append(("evict", ids)) if ids else None,
                writer=NS(release_requests=lambda reqs: calls.append(("drop", reqs)) if reqs else None),
            ),
            rank=1,
        )
        first_step = connector.ArchiveMetadata({}, {"a": pages}, {}, (), ())
        worker.handle_preemptions(first_step)
        self.assertIsNone(worker.build_connector_worker_meta())
        self.assertEqual(calls, [])
        output = NS(kv_connector_worker_meta=None)
        worker.publish_prefix_pages(first_step, output)
        self.assertEqual(output.kv_connector_worker_meta.ready, {binding: {1} for binding in pages.values()})
        self.assertEqual(calls, [("retain", "a", pages)])

        page = pages[0]
        next_step = connector.ArchiveMetadata({}, {}, {"b": (page,)}, (page,), ("a",))
        worker.handle_preemptions(next_step)
        worker.handle_preemptions(next_step)
        self.assertEqual(calls[1:], [("drop", ("a",)), ("borrow", "b", (page,)), ("evict", (page,))])
        metadata = worker.build_connector_worker_meta()
        self.assertEqual(metadata.evicted, {page: {1}})
        self.assertEqual(metadata.dropped, {"a": {1}})

    def test_unpublished_worker_bindings_wait_for_the_existing_put(self):
        state_module = importlib.import_module(f"{connector.__package__}.state")
        pool = state_module.DDRSlotPool(8)
        keys = pool.take(2)
        state = NS(keys=keys, addresses=[101])
        put_calls = []
        writer = NS(
            groups=[NS(geometry=GEOMETRY, runtime_key=GEOMETRY)],
            slots={GEOMETRY: pool},
            runtimes={GEOMETRY: NS(batch_free=lambda keys: None)},
            requests={"a": [state]},
            pending_put=None,
            policy=NS(publish=lambda *args: put_calls.append(args)),
            release_requests=lambda ids: None,
        )
        worker = self.connector
        worker.bind_archive(connector.RequestSnapshotStore(writer))
        first = connector.ArchiveMetadata({}, {"a": {0: 10, 1: 11}}, {}, (), ())
        later = connector.ArchiveMetadata({}, {}, {}, (), ())
        output = NS(kv_connector_worker_meta=None)
        worker.publish_prefix_pages(first, output)
        self.assertEqual(output.kv_connector_worker_meta.ready, {10: {0}})
        for _ in range(31):
            output = NS(kv_connector_worker_meta=None)
            worker.publish_prefix_pages(later, output)
            self.assertIsNone(output.kv_connector_worker_meta)
        self.assertEqual(put_calls, [])
        self.assertEqual(pool.references[keys[1]], 1)

        state.addresses.append(102)  # Original batched Put completed.
        worker.publish_prefix_pages(later, output)
        self.assertEqual(output.kv_connector_worker_meta.ready, {11: {0}})
        self.assertEqual(pool.references[keys[1]], 2)
        self.assertEqual(put_calls, [])

        state.addresses.clear()
        worker.publish_prefix_pages(
            connector.ArchiveMetadata({}, {"a": {2: 12, 3: 13}}, {}, (), ()),
            NS(kv_connector_worker_meta=None),
        )
        worker.handle_preemptions(connector.ArchiveMetadata({}, {}, {}, (12,), ("a",)))
        ack = worker.build_connector_worker_meta()
        self.assertEqual(ack.evicted, {12: {0}})
        self.assertEqual(ack.unavailable, {13})
        self.assertEqual(put_calls, [])

    def test_unavailable_target_page_invalidates_native_binding(self):
        _, pages = self.publish_source()
        missing = pages[0]
        self.worker_ack(unavailable={missing}, ready={missing: {0, 1}})
        self.assertEqual(set(self.evicted), {1, 5, 9})
        self.assertEqual(self.step().evict, (missing,))

    def test_lookup_and_cancelled_admission_do_not_charge_ddr(self):
        req = request("tentative")
        self.set_capacity(7)
        self.manager.get_computed_blocks(req)
        self.assertEqual(self.connector.get_num_new_matched_tokens(req, 0), (0, False))
        self.assertEqual(self.connector._usage_pages("other", 0, ()), 0)
        self.assertTrue(self.connector.admit_target_ddr(req))
        self.assertEqual(self.connector._usage_pages("other", 0, ()), 7)
        self.connector.cancel_target_ddr_admission(req.request_id)
        self.assertEqual(self.connector._usage_pages("other", 0, ()), 0)

    def test_resident_and_offload_share_fragmented_pages(self):
        cap = catalog.Capacity(128, {GEOMETRY: 100}, {GEOMETRY: 1}, 12, 3, 512)
        handshake = connector.ArchiveHandshake(cap)
        self.connector.set_xfer_handshake_metadata({0: handshake, 1: handshake})
        for name in ("a", "b", "c", "d"):
            self.assertTrue(self.connector.admit_target_ddr(request(name, 256)))
        self.connector.cancel_target_ddr_admission("a")
        self.connector.cancel_target_ddr_admission("c")
        short = request("short", 384)
        self.assertTrue(self.connector.admit_target_ddr(short))
        self.connector.update_state_after_alloc(short, None, 0)
        long = request("long", 512)
        self.assertFalse(self.connector.admit_target_ddr(long))
        self.connector.cancel_target_ddr_admission("d")
        self.assertTrue(self.connector.admit_target_ddr(long))
        self.connector.update_state_after_alloc(long, None, 0)
        bindings = self.step(("short", "long")).hbm_bindings
        self.assertEqual(bindings, {"short": (True, (1, 2, 3, 7)), "long": (False, (8, 9, 10))})
        self.assertEqual(self.step(("short", "long")).hbm_bindings, {})

    def test_preempted_request_waits_for_cleanup_before_rebinding(self):
        source, _ = self.publish_source()
        source.num_preemptions = 1
        self.assertFalse(self.connector.admit_target_ddr(source))
        self.assertEqual(self.step(preempted=("a",)).drop, ("a",))
        self.worker_ack(dropped={"a": {0}})
        self.assertFalse(self.connector.admit_target_ddr(source))
        self.worker_ack(dropped={"a": {1}})
        self.assertTrue(self.connector.admit_target_ddr(source))
