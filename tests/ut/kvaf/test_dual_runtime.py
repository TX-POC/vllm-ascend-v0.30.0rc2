# SPDX-License-Identifier: Apache-2.0
"""Two independent DDR owners, graph-stable chunk counts and archive routing."""

import importlib
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from . import test_adapter as helpers
from . import test_prefetch as prefetch_tests

package = helpers.PACKAGE.__name__
runtime_module = importlib.import_module(f"{package}.runtime")
transfer = importlib.import_module(f"{package}.transfer")
state = importlib.import_module(f"{package}.state")
archive_module = helpers.load_prefix_module()
GEOMETRY = (656, 128)
AICPU_KEY = (*GEOMETRY, "gather_read")


class Streams:
    def __init__(self):
        self.events = []
        self.current = self.make_stream("compute")

    def make_stream(self, name):
        return NS(name=name, wait_event=lambda event: self.events.append(("wait", name)), synchronize=Mock())

    def Stream(self, device=None):
        return self.make_stream("aicpu")

    def Event(self):
        return NS(record=lambda stream: self.events.append(("record", stream.name)))

    def current_stream(self, device=None):
        return self.current

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


class TestAICPUStreamAndChunks(unittest.TestCase):
    def setUp(self):
        self.npu = Streams()
        self.patch = patch.object(torch, "npu", self.npu, create=True)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.native = NS(batch_get=Mock(side_effect=self.get), check_batch_get_status=Mock())
        self.calls = []
        self.capacity = 17 * 4 * 2048
        self.runtime = runtime_module.AICPURuntime(self.native, "cpu", self.capacity)

    def get(self, *args, **kwargs):
        indices, offsets, count, destinations, output = args[-5:]
        self.assertLessEqual(indices.numel(), 65536)
        self.assertEqual(kwargs, {"synchronize": False})
        self.assertIs(self.npu.current, self.runtime.stream)
        active = int(count[0])
        self.calls.append((indices.numel(), active))
        output[destinations[:active].long(), 0] = indices[:active] + offsets[:active]

    def test_large_mtp_get_uses_device_counts_and_global_destinations(self):
        indices = torch.arange(self.capacity, dtype=torch.int32)
        offsets = torch.full_like(indices, 7)
        count = torch.zeros(1, dtype=torch.int32)
        output = torch.empty((self.capacity, 1), dtype=torch.int32)
        addresses, valid = torch.ones(1, dtype=torch.int64), torch.ones(1, dtype=torch.uint8)
        pointer = self.runtime.chunk_counts.data_ptr()
        for active in (0, 1, 65536, 65537, self.capacity, 17):
            output.fill_(-1)
            count.fill_(active)
            self.calls.clear()
            self.runtime.batch_get(addresses, valid, indices, offsets, count, indices, output)
            self.assertEqual(sum(value for _, value in self.calls), active)
            self.assertEqual(len(self.calls), 3)
            self.assertTrue(torch.equal(output[:active, 0], indices[:active] + 7))
            self.assertTrue(bool((output[active:] == -1).all()))
            self.assertEqual(self.runtime.chunk_counts.data_ptr(), pointer)
        self.assertEqual(
            self.npu.events[:4], [("record", "compute"), ("wait", "aicpu"), ("record", "aicpu"), ("wait", "compute")]
        )

    def test_small_get_preserves_count_and_no_extra_events_on_prefetch_stream(self):
        values = torch.arange(4, dtype=torch.int32)
        count = torch.tensor([3], dtype=torch.int32)
        output = torch.full((4, 1), -1, dtype=torch.int32)
        with self.npu.stream(self.runtime.stream):
            self.runtime.batch_get(NS(device_table=True), values, values, count, values, output)
        self.assertEqual(self.npu.events, [])
        self.assertIs(self.native.batch_get.call_args.args[-3], count)
        self.runtime.check_status()
        self.native.check_batch_get_status.assert_called_once_with(stream=self.runtime.stream)

    def test_error_drains_and_propagates_before_descriptor_reuse(self):
        self.native.batch_get.side_effect = RuntimeError("native failure")
        values = torch.zeros(1, dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "native failure"):
            self.runtime.batch_get(NS(), values, values, values, values, values.view(1, 1))
        self.runtime.stream.synchronize.assert_called_once()

    def test_retained_device_error_is_reported_at_lifecycle_boundary(self):
        self.runtime.check_status()
        self.native.check_batch_get_status.assert_not_called()
        self.runtime.submitted = True
        self.native.check_batch_get_status.side_effect = RuntimeError("device failure")
        with self.assertRaisesRegex(RuntimeError, "device failure"):
            self.runtime.check_status()

    def test_graph_status_checks_each_live_lease_on_the_prefetch_stream(self):
        owner = NS(leases=(11, 12))
        self.native.graph_resources = Mock(return_value=owner)
        self.assertIs(self.runtime.graph_resources(), owner)
        self.runtime.submitted = True
        self.runtime.check_status()
        calls = self.native.check_batch_get_status.call_args_list
        self.assertEqual([call.kwargs.get("graph_lease", 0) for call in calls], [0, 11, 12])
        self.assertTrue(all(call.kwargs["stream"] is self.runtime.stream for call in calls))
        owner.leases = ()  # Released graph nodes must not be queried again.
        self.native.check_batch_get_status.reset_mock()
        self.runtime.check_status()
        self.native.check_batch_get_status.assert_called_once_with(stream=self.runtime.stream)

    def test_unused_batch_graphs_do_not_prevent_checking_replayed_leases(self):
        unused, used = NS(leases=(11, 12)), NS(leases=(21, 22))
        self.runtime.graph_owners = [unused, used]
        self.runtime.submitted = True

        def check(*, stream, graph_lease=0):
            if graph_lease in unused.leases:
                raise ValueError("Gather graph has not been replayed")

        self.native.check_batch_get_status.side_effect = check
        self.runtime.check_status()
        self.assertEqual(
            [call.kwargs.get("graph_lease", 0) for call in self.native.check_batch_get_status.call_args_list],
            [0, 11, 12, 21, 22],
        )

    def test_unused_graph_does_not_hide_a_device_error_in_another_graph(self):
        self.runtime.graph_owners = [NS(leases=(11,)), NS(leases=(21,))]
        self.runtime.submitted = True

        def check(*, stream, graph_lease=0):
            if graph_lease == 11:
                raise ValueError("Gather graph has not been replayed")
            if graph_lease == 21:
                raise RuntimeError("GatherRead worker 0 failed: result=7")

        self.native.check_batch_get_status.side_effect = check
        with self.assertRaisesRegex(RuntimeError, "GatherRead worker 0 failed"):
            self.runtime.check_status()

    def test_partially_replayed_graph_is_not_treated_as_unused(self):
        self.runtime.graph_owners = [NS(leases=(11, 12))]
        self.runtime.submitted = True
        for statuses in (
            [None, ValueError("Gather graph has not been replayed"), None],
            [None, None, ValueError("Gather graph has not been replayed")],
        ):
            self.native.check_batch_get_status.side_effect = statuses
            with self.assertRaisesRegex(ValueError, "Gather graph has not been replayed"):
                self.runtime.check_status()

    def test_only_the_exact_per_lease_unused_state_is_ignored(self):
        self.runtime.graph_owners = [NS(leases=(11,))]
        self.runtime.submitted = True
        for error in (
            ValueError("Get graph lease not found"),
            ValueError("Gather graph has not been replayed; device failure"),
            RuntimeError("Gather graph has not been replayed"),
        ):
            with self.subTest(error=repr(error)):
                self.native.check_batch_get_status.side_effect = [None, error]
                with self.assertRaises(type(error)) as raised:
                    self.runtime.check_status()
                self.assertIs(raised.exception, error)

    def test_eager_status_errors_are_not_treated_as_unused_graphs(self):
        self.runtime.submitted = True
        error = ValueError("Gather graph has not been replayed")
        self.native.check_batch_get_status.side_effect = error
        with self.assertRaises(ValueError) as raised:
            self.runtime.check_status()
        self.assertIs(raised.exception, error)


class ByteRuntime:
    def __init__(self, base):
        self.base, self.pages = base, {}
        self.puts = 0

    def batch_put(self, keys, source, input_offsets, lengths):
        self.puts += 1
        for key, offset, length in zip(keys, input_offsets, lengths):
            self.pages[key] = source[offset : offset + length].clone()

    def prepare_access_table(self, keys):
        return keys

    def access_table_view(self, keys):
        return dict(
            addresses=[self.base + key * 128 * 656 for key in keys],
            valid=[1] * len(keys),
            lengths=[len(self.pages[key]) for key in keys],
        )

    def release_access_table(self, keys):
        pass

    def batch_free(self, keys):
        for key in keys:
            del self.pages[key]


class TestSeparateDDROwnership(unittest.TestCase):
    def setUp(self):
        self.aiv, self.aicpu = ByteRuntime(1 << 24), ByteRuntime(1 << 28)
        self.caches = {f"l{i}": torch.full((8, 128, 1, 656), i + 17, dtype=torch.int8) for i in range(4)}
        layouts = tuple(helpers.layout(656, name) for name in self.caches)
        self.writer = transfer.KVTransfer(
            {GEOMETRY: self.aiv, AICPU_KEY: self.aicpu}, {GEOMETRY: 64, AICPU_KEY: 192}, layouts, self.caches
        )
        for layer in self.writer.groups[1:]:
            layer.runtime_id = AICPU_KEY
        self.writer.configure_slot_regions()
        self.policy = NS(
            group_sizes=(1, 1, 1, 1),
            bytes_outputs=[cache.view(-1) for cache in self.caches.values()],
            requests={"a": NS(num_prompt_tokens=128)},
            _source_offset=lambda req, page: page * 128 * 656,
        )
        self.policy.publish = lambda req, tokens: self.writer.publish_batch(self.policy, {req: tokens}, "prefill")
        self.writer.policy = self.policy
        self.writer.requests["a"] = [state.RequestGroupState(state.RequestCacheState(128)) for _ in range(4)]

    def test_put_uses_own_ddr_with_overlapping_slot_ids(self):
        self.policy.publish("a", 128)
        self.assertEqual((self.aiv.puts, self.aicpu.puts), (1, 3))
        rows = self.writer.requests["a"]
        self.assertEqual(rows[0].keys, rows[1].keys)  # Same integer key, different Runtime.
        for i, row in enumerate(rows):
            runtime = self.aiv if i == 0 else self.aicpu
            self.assertTrue(bool((runtime.pages[row.keys[0]] == i + 17).all()))
            self.assertEqual(row.addresses[0], runtime.base + row.keys[0] * 128 * 656)
        self.writer.release_requests(("a",))
        self.assertFalse(self.aiv.pages or self.aicpu.pages)

    def test_archive_retain_restore_and_evict_are_partitioned(self):
        self.policy.publish("a", 128)
        archive = archive_module.RequestSnapshotStore(self.writer)
        self.assertEqual(archive.capacity.cost(128), {GEOMETRY: 1, AICPU_KEY: 3})
        self.assertEqual(archive.retain_pages("a", {0: 1}), (0,))
        self.writer.release_requests(("a",))
        self.assertNotIn("a", self.writer.requests)
        archive.borrow_pages("b", (1,))
        archive.release_pages((1,))
        self.assertTrue(self.aiv.pages and self.aicpu.pages)  # Active borrower still owns all four layers.
        self.writer.release_requests(("b",))
        self.assertFalse(self.aiv.pages or self.aicpu.pages)
        self.assertTrue(all(not pool.references for pool in self.writer.slots.values()))

    def test_target_budget_and_regions_follow_each_runtime(self):
        layouts = tuple(layer.layout for layer in self.writer.groups)
        keys = {layer.layout.layer_names: layer.runtime_key for layer in self.writer.groups}
        weights = helpers.layout_module.runtime_weights(layouts, runtime_keys=keys)
        self.assertEqual(weights, {GEOMETRY: 672, AICPU_KEY: 2016})
        self.assertEqual(self.writer.slots[GEOMETRY].regions, {0: (0, 64)})
        self.assertEqual(self.writer.slots[AICPU_KEY].regions, {1: (0, 64), 2: (64, 128), 3: (128, 192)})

    def test_unified_sdk_background_put_needs_no_legacy_capability_flag(self):
        fake = NS(Stream=lambda **kwargs: NS(device="cpu"), Event=Mock, current_stream=lambda device: None)
        self.addCleanup(self.writer.close_put)
        with (
            patch.object(torch, "npu", fake, create=True),
            patch.object(
                self.writer,
                "_background_put",
                side_effect=lambda policy, batches, produced: (self.writer._execute_put(policy, batches, "decode"), 0),
            ),
        ):
            self.writer.start_decode_put("cpu")
            self.assertIsNotNone(self.writer.put_executor)
            self.writer.submit_decode(self.policy, {"a": 128})
            self.writer.poll_put(wait=True)
        self.assertEqual((self.aiv.puts, self.aicpu.puts), (1, 3))
        self.writer.release_requests(("a",))


class TestDualServingPolicy(unittest.TestCase):
    setUp = prefetch_tests.TestLayerwisePrefetch.setUp
    chunk = prefetch_tests.TestLayerwisePrefetch.chunk
    bind = prefetch_tests.TestLayerwisePrefetch.bind
    attention = prefetch_tests.TestLayerwisePrefetch.attention
    native = prefetch_tests.TestSharedLiduPlan.native
    share = prefetch_tests.TestSharedLiduPlan.share
    forward = prefetch_tests.TestSharedLiduPlan.forward

    def configure_writer(self):
        native = prefetch_tests.fixture.Runtime()
        native.check_batch_get_status = Mock()
        self.writer.runtimes[AICPU_KEY] = runtime_module.AICPURuntime(native, "cpu", self.pool.max_requests * 4 * 2048)
        self.writer.slots = {GEOMETRY: state.DDRSlotPool(128), AICPU_KEY: state.DDRSlotPool(384)}
        for layer in self.writer.groups[1:]:
            layer.runtime_id = AICPU_KEY
        original = native.batch_get

        def get(*args, **kwargs):
            layer = next(i for i, output in enumerate(self.hot.bytes_outputs) if output is args[-1])
            self.log.append(("get", layer, self.npu.current.name))
            return original(*args, **kwargs)

        native.batch_get = get

    test_shared_plan_fetches_distinct_layer_bytes = (
        prefetch_tests.TestSharedLiduPlan.test_one_plan_four_distinct_layer_payloads
    )
    test_followers_keep_one_lidu = prefetch_tests.TestSharedLiduPlan.test_followers_do_not_run_lidu_or_add_gather
    test_shared_lru_counts_all_layers = (
        prefetch_tests.TestSharedLiduPlan.test_shared_lru_feedback_commits_once_and_counts_all_layers
    )

    def test_request_release_accepts_an_unused_graph_and_checks_the_used_graph(self):
        self.share()
        self.forward()
        runtime = self.writer.runtimes[AICPU_KEY]
        runtime.graph_owners = [NS(leases=(11,)), NS(leases=(21,))]

        def check(*, stream, graph_lease=0):
            if graph_lease == 11:
                raise ValueError("Gather graph has not been replayed")

        runtime.native.check_batch_get_status.side_effect = check
        self.writer.release_requests(("a",))
        self.assertNotIn("a", self.writer.requests)
        self.assertNotIn("a", self.hot.owners)
        self.assertTrue(
            any(call.kwargs.get("graph_lease") == 21 for call in runtime.native.check_batch_get_status.call_args_list)
        )


class TestDualRuntimeAdapter(unittest.TestCase):
    setUp = helpers.TestKVAFAdapter.setUp

    def make_adapter(self):
        config = helpers.KVAFConfig(
            enabled=True,
            build_dir=str(self.build_dir),
            ddr_size_gb=0.001,
            physical_group_size=1,
            decode_index_share_group_size=4,
            dual_runtime=True,
        )
        return helpers.adapter_module.KVAFAdapter(
            config,
            0,
            tuple(helpers.layout(656, str(i)) for i in range(4)),
            aicpu_layers=frozenset(("1", "2", "3")),
            log_dir=self.build_dir,
            tp_rank=0,
            dp_rank=0,
        )

    def test_second_runtime_failure_closes_both_sessions(self):
        adapter = self.make_adapter()
        self.fail_at = 2
        with (
            patch.object(adapter, "_native_log", return_value=nullcontext()),
            self.assertRaisesRegex(RuntimeError, "allocation failed"),
        ):
            adapter.connect()
        self.assertEqual(len(self.runtimes), 2)
        self.assertFalse(adapter.runtimes or adapter.slot_counts)
        for runtime in self.runtimes:
            runtime.shutdown.assert_called_once()

    def test_old_sdk_is_rejected_before_initialization(self):
        self.sdk.NpuRuntime = Mock(spec=())
        with self.assertRaisesRegex(RuntimeError, "install_kvaf.sh --dual-runtime"):
            self.make_adapter().connect()
        self.sdk.NpuRuntime.assert_not_called()

    def test_configuration_validates_runtime_constraints(self):
        config = self.make_adapter().config
        for values in (
            dict(physical_group_size=4),
            dict(decode_index_share_group_size=1),
            dict(transport="ubmem"),
            dict(decode_backend="li_fetch"),
            dict(npu_core_count=9),
            dict(dual_runtime=1),
        ):
            with self.assertRaises(ValueError):
                replace(config, **values)

    def test_partition_budget_and_official_constructor(self):
        names = tuple(str(i) for i in range(78))
        followers = frozenset(str(i) for i in range(3, 78) if (i - 2) % 4)
        config = helpers.KVAFConfig(
            enabled=True,
            build_dir=str(self.build_dir),
            ddr_size_gb=1,
            physical_group_size=1,
            decode_index_share_group_size=4,
            dual_runtime=True,
        )
        adapter = helpers.adapter_module.KVAFAdapter(
            config,
            0,
            tuple(helpers.layout(656, name) for name in names),
            aicpu_layers=followers,
            log_dir=self.build_dir,
            tp_rank=0,
            dp_rank=0,
        )
        with (
            patch.object(adapter, "_native_log", return_value=nullcontext()),
            patch.object(runtime_module, "AICPURuntime", side_effect=lambda native, *args: native),
        ):
            adapter.connect()
            self.assertEqual(set(adapter.runtimes), {GEOMETRY, AICPU_KEY})
            calls = self.sdk.NpuRuntime.call_args_list
            self.assertEqual(self.sdk.GetExecutionConfig.call_args_list[0].args, ("urma", "aiv", "direct"))
            self.assertEqual(self.sdk.GetExecutionConfig.call_args_list[1].args, ("urma", "aicpu", "gather"))
            self.assertEqual(self.sdk.PutExecutionConfig.call_args_list[1].args, ("urma", "aicpu"))
            for direction in ("put", "get"):
                resources = calls[1].kwargs[f"{direction}_resources"][0][1]
                self.assertEqual(resources, {"cores": config.npu_core_count})
            self.assertNotIn("reuse_device_ra", calls[0].kwargs)
            sizes = [runtime.initialize.call_args.args[0] for runtime in self.runtimes]
            self.assertLessEqual(sum(sizes), 1 << 30)
            self.assertGreater(sizes[1], sizes[0])
            self.assertEqual(sum(len(key) == 3 for key in adapter.runtime_keys.values()), 57)
            adapter.close()
