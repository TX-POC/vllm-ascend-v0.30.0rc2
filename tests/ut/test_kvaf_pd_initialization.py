# SPDX-License-Identifier: Apache-2.0
"""Host-only regression: competing TCP clients cannot initialize one K together."""

import importlib
import socket
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import test_kvaf_pd_integration as integration
import torch

from tests.ut.kvaf import test_adapter as helpers

INIT = importlib.import_module(f"{helpers.PACKAGE.__name__}.pd.initialization")
RUNTIME = importlib.import_module(f"{helpers.PACKAGE.__name__}.pd.runtime")
AUTOTUNE = importlib.import_module(f"{helpers.PACKAGE.__name__}.autotune")


class TestMultiMRSDKContract(unittest.TestCase):
    @staticmethod
    def sdk(build):
        return NS(
            __file__=str(build / "python/kvaf/__init__.py"),
            ExecutionResources=NS,
            PutExecutionConfig=lambda *args: args,
            GetExecutionConfig=lambda *args: args,
            CpuPullOptions=NS,
            NpuPullOptions=NS(verify_completion=False),
            NpuRuntime=NS(
                graph_resources=lambda: None,
                cancel_cpu_pull=lambda: None,
                listen_hbm=lambda: None,
                cancel_raw_addr=lambda: None,
                submit_cpu_pull=lambda: None,
                batch_get_raw_addr=lambda: None,
            ),
            CpuPullHbmSource=object,
            NpuPullHbmSource=object,
            ReadyToken=NS(mr_id=None),
            CpuPullSourceDesc=NS(mr_length=None),
        )

    def test_new_api_loads_only_from_configured_build(self):
        with TemporaryDirectory() as directory:
            build = Path(directory)
            sdk = self.sdk(build)
            with patch.object(RUNTIME.importlib, "import_module", return_value=sdk):
                self.assertIs(RUNTIME.load_sdk(build), sdk)
                with self.assertRaisesRegex(RuntimeError, "outside configured"):
                    RUNTIME.load_sdk(build / "other")

    def test_parallel_bindings_are_required_only_when_enabled(self):
        with TemporaryDirectory() as directory:
            build = Path(directory)
            sdk = self.sdk(build)
            with patch.object(RUNTIME.importlib, "import_module", return_value=sdk):
                self.assertIs(RUNTIME.load_sdk(build), sdk)
                with self.assertRaisesRegex(RuntimeError, "initialize_parallel_cpu_pull"):
                    RUNTIME.load_sdk(build, cross_layer_pull=True)
                sdk.NpuRuntime.initialize_parallel_cpu_pull = lambda: 2
                with self.assertRaisesRegex(RuntimeError, "prepare_parallel_cpu_pull"):
                    RUNTIME.load_sdk(build, cross_layer_pull=True)
                sdk.NpuRuntime.prepare_parallel_cpu_pull = lambda: None
                self.assertIs(RUNTIME.load_sdk(build, cross_layer_pull=True), sdk)

    def test_old_and_intermediate_apis_fail_before_runtime_allocation(self):
        with TemporaryDirectory() as directory:
            build = Path(directory)
            for kind, field in (
                ("NpuRuntime", "listen_hbm"),
                ("NpuRuntime", "cancel_raw_addr"),
                ("NpuPullOptions", "verify_completion"),
                ("ReadyToken", "mr_id"),
                ("CpuPullSourceDesc", "mr_length"),
            ):
                sdk = self.sdk(build)
                delattr(getattr(sdk, kind), field)
                with (
                    self.subTest(field=field),
                    patch.object(RUNTIME.importlib, "import_module", return_value=sdk),
                    self.assertRaisesRegex(
                        RuntimeError, "checked synchronous" if field == "verify_completion" else field
                    ),
                ):
                    RUNTIME.load_sdk(build)


class TestInitializationAdmission(unittest.TestCase):
    def setUp(self):
        self.server = INIT.InitializationServer(("127.0.0.1", 0))
        self.endpoint = f"127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def slot(self, endpoint="k:28997", timeout=3):
        return INIT.initialization_slot(self.endpoint, endpoint, timeout=timeout)

    def test_eight_independent_connections_serialize_sdk_work(self):
        barrier = threading.Barrier(8)
        mutex = threading.Lock()
        active = 0
        maximum = 0

        def initialize(_):
            nonlocal active, maximum
            barrier.wait(timeout=3)
            with self.slot():
                with mutex:
                    active += 1
                    maximum = max(maximum, active)
                time.sleep(0.02)
                with mutex:
                    active -= 1

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(initialize, range(8)))
        self.assertEqual(maximum, 1)
        self.assertFalse(self.server.gate("k:28997").blocked)

    def test_different_k_endpoints_do_not_block_each_other(self):
        barrier = threading.Barrier(2)

        def initialize(endpoint):
            with self.slot(endpoint):
                barrier.wait(timeout=2)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(initialize, ("k1:28997", "k2:28997")))

    def test_waiter_timeout_does_not_release_owner_or_poison_gate(self):
        with self.slot():
            with self.assertRaisesRegex(RuntimeError, "SDK was not called"), self.slot(timeout=1):
                self.fail("waiter entered while owner is active")
            self.assertTrue(self.server.gate("k:28997").active)
        with self.slot():
            pass

    def test_native_error_poison_blocks_following_initializers(self):
        with self.assertRaisesRegex(ValueError, "native failure"), self.slot():
            raise ValueError("native failure")
        with self.assertRaisesRegex(RuntimeError, "previous initializer failed/disconnected"), self.slot():
            self.fail("poisoned endpoint admitted another initializer")

    def test_owner_disconnect_never_automatically_transfers_admission(self):
        host, port = INIT.validate_endpoint(self.endpoint)
        with socket.create_connection((host, port), timeout=3) as connection:
            INIT._send(connection, {"endpoint": "k:28997", "timeout": 3})
            with connection.makefile("rb") as reader:
                self.assertEqual(INIT._receive(reader), {"status": "granted"})
        with self.assertRaisesRegex(RuntimeError, "previous initializer failed/disconnected"), self.slot():
            self.fail("disconnected owner was silently replaced")


class TestInitializationIntegration(unittest.TestCase):
    def test_legacy_cpu_pull_waits_for_background_put_without_holding_runtime_lock(self):
        runtime = RUNTIME.SerializedRuntime(Mock())
        put_started, release_put, pull_waiting = threading.Event(), threading.Event(), threading.Event()

        def put():
            with runtime.background_put():
                put_started.set()
                if not release_put.wait(3):
                    raise TimeoutError("test timed out waiting for Decode")

        def pull():
            # The context is reusable when the foreground lock is retried.
            class ObservedRuntimeLock:
                def __enter__(self):
                    runtime.lock.acquire()
                    pull_waiting.set()

                def __exit__(self, *_):
                    runtime.lock.release()

            with runtime.legacy_cpu_pull(ObservedRuntimeLock()):
                self.assertTrue(release_put.is_set())

        with ThreadPoolExecutor(max_workers=2) as executor:
            batch_put = executor.submit(put)
            try:
                self.assertTrue(put_started.wait(2))
                cpu_pull = executor.submit(pull)
                self.assertTrue(pull_waiting.wait(2))
                self.assertTrue(runtime.lock.acquire(timeout=1))
                runtime.lock.release()
                self.assertFalse(cpu_pull.done())
            finally:
                release_put.set()
            batch_put.result(timeout=3)
            cpu_pull.result(timeout=3)

    def test_feature_off_opens_no_socket(self):
        with (
            patch.object(INIT.socket, "create_connection") as connect,
            INIT.initialization_slot("", "k:28997", timeout=120),
        ):
            pass
        connect.assert_not_called()

    def test_config_is_validated_on_d_and_rejected_on_p(self):
        config = integration.config()
        self.assertEqual(integration.CONFIG.PDConfig.from_vllm(config).initialization_coordinator, "")
        config.kv_transfer_config.kv_connector_extra_config = {"initialization_coordinator": "coordinator:28998"}
        self.assertEqual(integration.CONFIG.PDConfig.from_vllm(config).initialization_coordinator, "coordinator:28998")
        for value in (None, False, 1, "host", "host:0", "host:65536", " "):
            config.kv_transfer_config.kv_connector_extra_config = {"initialization_coordinator": value}
            with self.subTest(value=value), self.assertRaises(ValueError):
                integration.CONFIG.PDConfig.from_vllm(config)
        config = integration.config(producer=True)
        config.kv_transfer_config.kv_connector_extra_config["initialization_coordinator"] = "coordinator:28998"
        with self.assertRaisesRegex(ValueError, "D consumers only"):
            integration.CONFIG.PDConfig.from_vllm(config)

    def test_pd_adapter_wraps_all_sdk_initialization_calls(self):
        with TemporaryDirectory() as directory:
            build = Path(directory)
            (build / "bin").mkdir()
            for kind in ("get", "put", "get_raw_addr"):
                (build / "bin" / f"kvaf_execute_batch_{kind}_kernels.o").touch()
            config = helpers.KVAFConfig(enabled=True, build_dir=directory, ddr_size_gb=16)
            adapter = RUNTIME.PDAdapter(
                config,
                0,
                (helpers.layout(656, "m"),),
                groups=(("m",),),
                receive_layers=1,
                log_dir=directory,
                tp_rank=0,
                dp_rank=0,
                initialization_coordinator="coord:28998",
                initialization_timeout=600,
            )
            self.addCleanup(adapter.close)
            native = Mock()
            entered = False

            class Slot:
                def __enter__(self):
                    nonlocal entered
                    entered = True

                def __exit__(self, *args):
                    nonlocal entered
                    entered = False

            def check(*args):
                self.assertTrue(entered)

            native.link_to.side_effect = check
            native.initialize.side_effect = check
            native.initialize_ddr.side_effect = check
            native.offload_region.side_effect = check
            with (
                patch.object(RUNTIME, "load_sdk", return_value=Mock(NpuRuntime=Mock(return_value=native))),
                patch.object(RUNTIME, "initialization_slot", return_value=Slot()) as slot,
                patch.object(adapter, "_native_log", return_value=nullcontext()),
            ):
                adapter.connect()
            slot.assert_called_once_with("coord:28998", adapter.cpu_address, timeout=600)
            native.initialize_ddr.assert_called_once_with(17179803648, 86016)
            native.offload_region.assert_called_once_with()
            self.assertFalse(adapter.graph_get_runtimes)

    @contextmanager
    def prefetch_adapter(self, **settings):
        build = Path(self.enterContext(TemporaryDirectory()))
        (build / "bin").mkdir()
        for kind in ("get", "put", "get_raw_addr"):
            (build / "bin" / f"kvaf_execute_batch_{kind}_kernels.o").touch()
        config = helpers.KVAFConfig.from_dict(
            {"enabled": True, "build_dir": str(build), "decode_prefetch_next_layer": True, **settings}, pd=True
        )
        adapter = RUNTIME.PDAdapter(
            config,
            0,
            (helpers.layout(656, "m"),),
            groups=(("m",),),
            receive_layers=1,
            log_dir=build,
            tp_rank=0,
            dp_rank=0,
        )
        self.addCleanup(adapter.close)
        native = Mock()
        native.graph_resources.side_effect = AssertionError("automatic graph scope cannot cover both streams")
        native.begin_get_graph.side_effect = (11, 12)
        sdk = TestMultiMRSDKContract.sdk(build)
        sdk.NpuPullOptions = NS
        sdk.NpuRuntime = Mock(return_value=native)
        main_stream, prefetch_stream = Mock(), Mock()
        npu = NS(Stream=Mock(return_value=prefetch_stream), Event=Mock(), current_stream=Mock(), stream=nullcontext)
        with (
            patch.object(RUNTIME, "load_sdk", return_value=sdk),
            patch.object(adapter, "_native_log", return_value=nullcontext()),
            patch.object(torch, "npu", npu, create=True),
        ):
            yield adapter, native, npu, main_stream, prefetch_stream

    def test_pd_lifetch_requires_urma_graph_binding_before_connecting(self):
        with self.prefetch_adapter(decode_backend="li_fetch") as (adapter, native, *_):
            RUNTIME.load_sdk.return_value.NpuRuntime.get_graph_urma_resources = None
            with self.assertRaisesRegex(RuntimeError, "get_graph_urma_resources"):
                adapter.connect()
            native.link_to.assert_not_called()

    def test_pd_lifetch_skips_autotune_and_captures_only_prefetch(self):
        adapter, native, npu, main_stream, prefetch_stream = self.enterContext(
            self.prefetch_adapter(
                decode_backend="li_fetch", batch_get_backend="auto", autotune_backends=["aiv", "gather_read"]
            )
        )
        with patch.object(adapter, "_select_get_backends") as tune:
            adapter.connect()
        tune.assert_not_called()
        key = (656, 128)
        runtime = adapter.runtimes[key]
        self.assertIsNone(runtime.main_get)
        self.assertFalse(adapter.graph_get_backends)
        self.assertFalse(adapter.graph_get_runtimes)
        self.assertIs(adapter.prefill_runtimes[key].native, runtime)
        adapter.writer = NS(runtimes=adapter.runtimes, close_put=Mock(), feedback=None)
        indices = torch.zeros(1, dtype=torch.int32)
        output = torch.zeros((1, 656), dtype=torch.int8)
        npu.current_stream.return_value = prefetch_stream

        def forward():
            adapter.decode_prefetch_runtime.batch_get(None, None, indices, indices, None, indices, output)

        with adapter.capture_get_resources(main_stream, forward) as on_replay:
            self.assertIs(adapter.writer.runtimes[key], runtime)
            self.assertIsNotNone(on_replay)
            forward()
        native.begin_get_graph.assert_called_once_with(("urma", "aicpu", "gather"), output, 1, stream=prefetch_stream)
        self.assertEqual(native.batch_get.call_args.kwargs["graph_lease"], 11)
        adapter.close_graph_resources()
        native.end_get_graph.assert_called_once()
        runtime.main_get = Mock()
        runtime.lease = Mock()
        args = (None, indices, indices, indices, indices, output)
        adapter.prefill_runtimes[key].batch_get(*args, synchronize=True)
        native.batch_get.assert_called_with(*args, synchronize=True, execution=("urma", "aiv", "direct"))
        runtime.batch_get(*args, synchronize=True)
        native.batch_get.assert_called_with(*args, synchronize=True)
        runtime.main_get.batch_get.assert_not_called()

    def test_pd_prefetch_uses_explicit_get_leases_on_both_streams(self):
        with self.prefetch_adapter() as (adapter, native, npu, main_stream, prefetch_stream):
            adapter.connect()
            key = (656, 128)
            runtime = adapter.runtimes[key]
            adapter.writer = NS(runtimes=adapter.runtimes, close_put=Mock(), feedback=None)
            indices = torch.zeros(1, dtype=torch.int32)
            offsets = torch.tensor([656], dtype=torch.int32)
            output = torch.zeros((1, 656), dtype=torch.int8)
            args = (None, None, indices, offsets, None, indices, output)

            def forward():
                npu.current_stream.return_value = main_stream
                adapter.writer.runtimes[key].batch_get(*args)
                npu.current_stream.return_value = prefetch_stream
                adapter.decode_prefetch_runtime.batch_get(*args)

            with adapter.capture_get_resources(main_stream, forward) as on_replay:
                self.assertIs(adapter.writer.runtimes[key].native, runtime)
                forward()
            self.assertIs(adapter.writer.runtimes[key], runtime)
            self.assertEqual(
                native.begin_get_graph.call_args_list,
                [
                    call(("urma", "aicpu", "gather"), output, 1, stream=prefetch_stream),
                    call(("urma", "aiv", "direct"), output, 1, stream=main_stream),
                ],
            )
            capture_calls = native.batch_get.call_args_list[-2:]
            self.assertEqual([get.kwargs["graph_lease"] for get in capture_calls], [12, 11])
            self.assertTrue(all(get.args[3] is offsets for get in capture_calls))
            npu.current_stream.return_value = main_stream
            on_replay(NS(num_tokens=4, num_reqs=1))
            runtime.failure = RuntimeError("unresolved Pull")
            adapter.close_graph_resources()
            native.check_batch_get_status.assert_called_once_with(
                execution=("urma", "aicpu", "gather"), stream=prefetch_stream, graph_lease=11
            )
            self.assertEqual(
                native.end_get_graph.call_args_list,
                [
                    call(11, stream=prefetch_stream, discard_result=True),
                    call(12, stream=main_stream, discard_result=False),
                ],
            )
            native.shutdown.assert_not_called()

    def test_pd_autotune_selects_main_get_and_shares_gather_budget_with_prefetch(self):
        build = Path(self.enterContext(TemporaryDirectory()))
        (build / "bin").mkdir()
        for kind in ("get", "put", "get_raw_addr"):
            (build / "bin" / f"kvaf_execute_batch_{kind}_kernels.o").touch()
        value = integration.config()
        value.additional_config["kvaf_config"].update(
            build_dir=str(build),
            batch_get_backend="auto",
            autotune_backends=["aiv", "gather_read"],
            decode_prefetch_next_layer=True,
        )
        integration.CONFIG.PDConfig.from_vllm(value)
        config = helpers.KVAFConfig.from_vllm_config(value)
        adapter = RUNTIME.PDAdapter(
            config,
            0,
            (helpers.layout(656, "m"),),
            groups=(("m",),),
            receive_layers=1,
            log_dir=build,
            tp_rank=0,
            dp_rank=0,
        )
        self.addCleanup(adapter.close)
        native = Mock()
        native.begin_get_graph.side_effect = (101, 102)
        sdk = TestMultiMRSDKContract.sdk(build)
        sdk.NpuPullOptions = NS
        sdk.NpuRuntime = Mock(return_value=native)
        caller, follower_stream, main_stream = Mock(), Mock(), Mock()
        npu = NS(
            Stream=Mock(side_effect=[follower_stream, main_stream]),
            Event=Mock(),
            current_stream=Mock(),
            stream=nullcontext,
        )
        measurements = {
            1: {"aiv_direct": [{"mean_us": 10, "bytes": 656}], "aicpu_gather": [{"mean_us": 20, "bytes": 656}]},
            8: {"aiv_direct": [{"mean_us": 40, "bytes": 656}], "aicpu_gather": [{"mean_us": 20, "bytes": 656}]},
        }
        aiv, gather = ("urma", "aiv", "direct"), ("urma", "aicpu", "gather")
        key = (656, 128)
        with (
            patch.object(RUNTIME, "load_sdk", return_value=sdk),
            patch.object(adapter, "_native_log", return_value=nullcontext()),
            patch.object(AUTOTUNE, "tune", return_value=measurements) as tune,
            patch.object(AUTOTUNE, "publish") as publish,
            patch.object(torch, "npu", npu, create=True),
        ):
            adapter.connect(autotune_batches={1, 8}, autotune_history=4096)
            tune.assert_called_once_with(adapter, {1, 8}, 4096)
            self.assertEqual(adapter.config.autotune_backends, ("aiv_direct", "aicpu_gather"))
            self.assertEqual(adapter.graph_get_backends, {1: "aiv_direct", 8: "aicpu_gather"})
            self.assertEqual(publish.call_args.args[1], adapter.graph_get_backends)
            options = sdk.NpuRuntime.call_args.kwargs
            self.assertEqual(options["default_put"], ("urma", "aiv"))
            self.assertEqual(options["default_get"], gather)
            self.assertCountEqual([execution for execution, _ in options["get_resources"]], [aiv, gather])
            self.assertEqual(adapter.prefill_runtimes[key].execution, aiv)
            self.assertEqual(adapter.graph_get_runtimes["aiv_direct"][key].execution, aiv)
            native.initialize_ddr.assert_called_once()
            native.offload_region.assert_called_once()

            runtime = adapter.runtimes[key]
            adapter.writer = NS(runtimes=adapter.runtimes, close_put=Mock(), feedback=None)
            index = torch.zeros(1, dtype=torch.int32)
            dest = torch.zeros((1, 656), dtype=torch.int8)
            args = (None, None, index, index, index, index, dest)

            def forward():
                npu.current_stream.return_value = main_stream
                adapter.writer.runtimes[key].batch_get(*args)
                npu.current_stream.return_value = follower_stream
                adapter.decode_prefetch_runtime.batch_get(*args)

            with adapter.capture_get_resources(caller, forward, batch=8) as on_replay:
                forward()
            self.assertIs(adapter.writer.runtimes[key], runtime)
            self.assertEqual(
                native.begin_get_graph.call_args_list,
                [call(gather, dest, 1, stream=follower_stream), call(gather, dest, 1, stream=main_stream)],
            )
            npu.current_stream.return_value = caller
            on_replay(NS(num_tokens=32, num_reqs=8))
            runtime.failure = RuntimeError("unresolved Pull")
            adapter.close_graph_resources()
            native.check_batch_get_status.assert_has_calls(
                [
                    call(execution=gather, stream=main_stream, graph_lease=102),
                    call(execution=gather, stream=follower_stream, graph_lease=101),
                ],
                any_order=True,
            )

    def test_adapter_rejected_admission_calls_no_sdk_initialization(self):
        with TemporaryDirectory() as directory:
            build = Path(directory)
            (build / "bin").mkdir()
            for kind in ("get", "put", "get_raw_addr"):
                (build / "bin" / f"kvaf_execute_batch_{kind}_kernels.o").touch()
            adapter = RUNTIME.PDAdapter(
                helpers.KVAFConfig(enabled=True, build_dir=directory),
                0,
                (helpers.layout(656, "m"),),
                groups=(("m",),),
                receive_layers=1,
                log_dir=directory,
                tp_rank=0,
                dp_rank=0,
                initialization_coordinator="coord:28998",
            )
            self.addCleanup(adapter.close)
            native = Mock()
            with (
                patch.object(RUNTIME, "load_sdk", return_value=Mock(NpuRuntime=Mock(return_value=native))),
                patch.object(RUNTIME, "initialization_slot", side_effect=RuntimeError("admission denied")),
                patch.object(adapter, "_native_log", return_value=nullcontext()),
                self.assertRaisesRegex(RuntimeError, "admission denied"),
            ):
                adapter.connect()
            native.link_to.assert_not_called()
            native.initialize.assert_not_called()
            native.initialize_ddr.assert_not_called()
            native.shutdown.assert_called_once()


if __name__ == "__main__":
    unittest.main()
