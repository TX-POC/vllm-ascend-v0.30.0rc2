# SPDX-License-Identifier: Apache-2.0
"""Packed archive ownership and single-layer Get byte addressing."""

import importlib
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import pytest
import torch

from . import test_adapter as helpers

package = helpers.PACKAGE.__name__
transfer = importlib.import_module(f"{package}.transfer")
state = importlib.import_module(f"{package}.state")
packed = importlib.import_module(f"{package}.packed_runtime")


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


class PackedBytes(ByteRuntime):
    def access_table_view(self, keys, device=None):
        result = super().access_table_view(keys)
        result["addresses"] = [self.base + key * 512 * 656 for key in keys]
        return result

    def batch_get(self, *args, **kwargs):
        if len(args) == 6:
            table, *args = args
            args = (table["addresses"], table["valid"], *args)
        addresses, valid, indices, offsets, count, destinations, output = args
        for j in range(int(count[0])):
            address = int(addresses[int(indices[j])]) + int(offsets[j]) - self.base
            key, offset = divmod(address, 512 * 656)
            output.view(-1, 656)[int(destinations[j])].copy_(self.pages[key][offset : offset + 656])


def fixture():
    native = PackedBytes(1 << 30)
    writer = transfer.KVTransfer.__new__(transfer.KVTransfer)
    main, follower = (656, 512), (656, 512, "gather_read")
    writer.runtimes = {main: native, follower: native}
    writer.slots = {main: state.DDRSlotPool(16), follower: state.DDRSlotPool(16)}
    writer.packed_members, writer.packed_followers = {}, set()
    writer._regions_ready = False
    writer.groups = [
        NS(runtime_key=main if i == 0 else follower, geometry=(656, 128), layout=helpers.layout(656, f"layer{i}"))
        for i in range(4)
    ]
    writer.requests = {"r": [state.RequestGroupState(state.RequestCacheState(128)) for _ in range(4)]}
    writer.verify = None
    writer.configure_packed_put(((0, 1, 2, 3),))
    writer.configure_slot_regions()
    data = torch.arange(256 * 4, dtype=torch.int32).remainder(251).to(torch.uint8)[:, None].expand(-1, 656).clone()
    policy = NS(
        bytes_outputs=[data for _ in range(4)],
        group_sizes=[1] * 4,
        requests={"r": NS(num_prompt_tokens=256)},
        _source_offset=lambda req, page: page * 128 * 656,
        hbm=NS(buffers=[data for _ in range(4)], put_source=Mock(side_effect=AssertionError("must not pack"))),
    )
    return writer, policy, native, data


def test_packed_put_reads_each_layer_and_page_without_repacking():
    writer, policy, native, data = fixture()
    policy.traffic_trace = Mock()
    for tokens in (128, 256):
        batches = writer._prepare_put(policy, {"r": tokens})
        assert len(batches) == 1
        # The background job must use its captured destinations, not the live request map.
        with patch.object(writer, "requests", {}):
            results = writer._execute_put(policy, batches, "decode")
        for _, addresses, jobs in results:
            writer._publish_result(addresses, jobs)
    assert native.puts == 2  # Two page publications, not eight layer publications.
    assert [c.args[2] for c in policy.traffic_trace.eager.call_args_list] == [128 * 656 * 4] * 2
    states = writer.requests["r"]
    assert all(s.keys == states[0].keys for s in states)
    assert list(writer.slots[(656, 512)].references.values()) == [4, 4]
    reader = packed.PackedGetRuntime(native, "gather", owns_native=False)
    indices = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    offsets = torch.tensor([0, 127 * 656, 0, 127 * 656], dtype=torch.int32)
    for layer, s in enumerate(states):
        output = torch.empty((4, 656), dtype=torch.uint8)
        reader.batch_get(
            torch.tensor(s.addresses), torch.ones(2), indices, offsets, torch.tensor([4]), torch.arange(4), output
        )
        assert torch.equal(output, data[torch.tensor([0, 127, 128, 255]) * 4 + layer])
    pool = writer.slots[(656, 512)]
    for s in states[:-1]:
        assert pool.release(s.keys) == []
    retired = pool.release(states[-1].keys)
    assert set(retired) == set(states[0].keys)
    native.batch_free(retired)
    assert not native.pages


def test_packed_gather_uses_one_output_range_and_preserves_destination_rows():
    layout = importlib.import_module(f"{package}.hbm_layout")
    hbm = layout.HBMLayout([1] * 4, [(0, 1, 2, 3)], 128, 128, "cpu")
    owner, _ = hbm.get_target(0, shared_registration=False)
    for layer in (3, 2, 1):
        output, lane = hbm.get_target(layer, shared_registration=True)
        assert (output.data_ptr(), output.numel()) == (owner.data_ptr(), owner.numel())
        slots = torch.tensor([0, 4, 127])
        output[slots * 4 + lane] = layer
        assert torch.all(hbm.outputs[layer][slots * 4] == layer)


def test_packed_graphs_keep_independent_streams_and_execution_leases():
    native = Mock()
    native.begin_get_graph.side_effect = [11, 12]
    main = packed.PackedGetRuntime(native, "direct", owns_native=True)
    follower = packed.PackedGetRuntime(native, "gather", owns_native=False)
    a, b = main.graph_resources(), follower.graph_resources()
    streams = [Mock(), Mock()]
    current = [streams[0]]
    npu = NS(current_stream=lambda: current[0])
    args = (
        torch.ones(1),
        torch.ones(1),
        torch.zeros(3, dtype=torch.int32),
        torch.zeros(3, dtype=torch.int32),
        torch.tensor([3]),
        torch.arange(3, dtype=torch.int32),
        torch.zeros((3, 656), dtype=torch.uint8),
    )
    with patch.object(torch, "npu", npu, create=True):
        with a.prepare(streams[0]), b.prepare(streams[1]):
            main.batch_get(*args)
            current[0] = streams[1]
            follower.batch_get(*args)
        with a.capture(streams[0]), b.capture(streams[1]):
            current[0] = streams[0]
            main.batch_get(*args)
            current[0] = streams[1]
            follower.batch_get(*args)
    calls = native.batch_get.call_args_list
    assert calls[-2].kwargs == dict(synchronize=False, execution="direct", graph_lease=12)
    assert calls[-1].kwargs == dict(synchronize=False, execution="gather", graph_lease=11)
    follower.shutdown()
    native.shutdown.assert_not_called()
    b.close(discard_result=True)
    a.close()
    main.shutdown()
    native.shutdown.assert_called_once()


@pytest.mark.parametrize(
    "backend",
    [
        None,
        "gather_read",
        "auto",
        "auto_fallback",
        "li_auto",
        "li_gather",
        "aiv_gather",
        "aiv_scatter",
        "aiv_gather_scatter",
    ],
)
def test_adapter_shares_packed_region_across_get_executions(backend):
    native_aiv = backend in ("aiv_gather", "aiv_scatter", "aiv_gather_scatter")
    fused = backend in ("li_auto", "li_gather")
    case = helpers.TestKVAFAdapter()
    case.setUp()
    adapter = None
    try:
        case.sdk.GetExecutionConfig.side_effect = lambda *args: args
        config = helpers.KVAFConfig(
            enabled=True,
            build_dir=str(case.build_dir),
            ddr_size_gb=0.01,
            physical_group_size=1,
            hbm_group_size=4,
            decode_index_share_group_size=4,
            dual_runtime=True,
            **(
                dict(
                    decode_backend="li_fetch",
                    transport_backend="auto" if backend == "li_auto" else "aiv_gather",
                    decode_prefetch_second_layer=True,
                )
                if fused
                else dict(batch_get_backend="auto" if backend == "auto_fallback" else backend)
            ),
        )
        names = tuple(f"layer{i}" for i in range(5))
        adapter = helpers.adapter_module.KVAFAdapter(
            config,
            0,
            tuple(helpers.layout(656, n) for n in names),
            log_dir=str(case.build_dir),
            tp_rank=0,
            dp_rank=0,
            groups=tuple((n,) for n in names),
            packed_groups=((1, 2, 3, 4),),
            aicpu_layers=frozenset(names[2:]),
        )
        device_type = torch.device
        autotune = importlib.import_module(f"{package}.autotune")
        adapter.is_autotune_reporter = False
        measurements = {
            3: {"ubmem_direct": [{"mean_us": 10}], "aicpu_gather": [{"mean_us": 20}]},
            16: {"ubmem_direct": [{"mean_us": 30}], "aicpu_gather": [{"mean_us": 20}]},
        }
        if backend == "li_auto":
            measurements = {
                3: {"aiv_direct": [{"mean_us": 10}], "aiv_gather": [{"mean_us": 20}]},
                16: {"aiv_direct": [{"mean_us": 30}], "aiv_gather": [{"mean_us": 20}]},
            }
        peer_failed = backend == "auto_fallback"

        def gather(value):
            if value is None and peer_failed:
                return [value, "reserve virtual address failed, ret=6"]
            return [value]

        with (
            patch.object(autotune, "tune", return_value=measurements),
            patch.object(autotune, "gather_cards", side_effect=gather),
            patch.object(torch, "npu", NS(Stream=lambda **kwargs: Mock(), Event=Mock), create=True),
            patch.object(torch, "device", side_effect=lambda value: device_type("cpu")),
        ):
            adapter.connect(autotune_batches={3, 16}, autotune_history=131328)
        # Retry closes both original sessions before recreating them on every rank.
        assert len(case.runtimes) == (4 if peer_failed else 2)
        if backend == "li_auto":
            assert adapter.graph_get_backends == {3: "aiv_direct", 16: "aiv_gather"}
        assert adapter.packed_groups == ((1, 2, 3, 4),)
        if peer_failed:
            assert adapter.graph_get_backends == {3: "aicpu_gather", 16: "aicpu_gather"}
            assert not adapter.graph_get_runtimes
            assert case.sdk.NpuRuntime.call_args.kwargs["transport_mode"] == "urma"
        main = adapter.runtimes[(656, 512)]
        if backend is not None and not fused and not native_aiv:
            main = main.native
        follower = adapter.runtimes[(656, 512, "gather_read")]
        assert follower.native.native is main.native
        assert case.sdk.NpuRuntime.call_args.kwargs["batch_get_tokens_per_block"] == 512
        resources = case.sdk.NpuRuntime.call_args.kwargs["get_resources"]
        expected = [("urma", "aicpu", "gather")]
        if fused:
            expected.insert(0, ("urma", "aiv", "gather"))
            lease = Mock()
            adapter.gather_leases[(656, 512)] = lease
        if backend is None or fused:
            expected.insert(0, ("urma", "aiv", "direct"))
        if backend == "auto":
            expected.append(("ubmem", "aiv", "direct"))
            assert case.sdk.NpuRuntime.call_args.kwargs["transport_mode"] == "urma+ubmem"
            packed_get = adapter.graph_get_runtimes["ubmem_direct"][(656, 512)]
            assert packed_get.native is main.native
            assert packed_get.source_stride == 4
            assert adapter.graph_get_runtimes["ubmem_direct"][(656, 128)].source_stride == 1
        aiv = ("urma", "aiv", "direct")
        if native_aiv:
            expected = [("urma", "aiv", backend.removeprefix("aiv_")), aiv, ("urma", "aicpu", "gather")]
            assert main.execution == expected[0]
            assert main.source_stride == 4
        elif backend is not None and not fused:
            expected.append(aiv)
        assert [r[0] for r in resources] == expected
        for execution, budget in resources:
            if fused and execution == ("urma", "aiv", "gather"):
                assert budget["cores"] == 2
            else:
                assert budget.keys() <= {"kernel_path"}
        prefill = adapter.prefill_runtimes[(656, 512, "gather_read")]
        assert prefill.native is main.native
        assert prefill.execution == aiv
        assert prefill.source_stride == 4
        assert follower.native.execution == ("urma", "aicpu", "gather")
        adapter.close()
        if fused:
            lease.close.assert_called_once()
        for runtime in case.runtimes:
            runtime.shutdown.assert_called_once()
    finally:
        if adapter is not None:
            adapter.close()
        case.doCleanups()


def test_packed_prefix_retains_one_physical_page_until_last_layer_releases():
    writer, policy, native, _ = fixture()
    batches = writer._prepare_put(policy, {"r": 128})
    for _, addresses, jobs in writer._execute_put(policy, batches, "decode"):
        writer._publish_result(addresses, jobs)
    archive = helpers.load_prefix_module().RequestSnapshotStore(writer)
    assert archive.capacity.cost(128) == {(656, 512): 1}
    assert archive.retain_pages("r", {0: 10}) == (0,)
    archive.borrow_pages("second", (10,))
    archive.release_pages((10,))
    pool = writer.slots[(656, 512)]
    for request in ("r", "second"):
        for s in writer.requests[request]:
            retired = pool.release(s.keys)
            if retired:
                native.batch_free(retired)
    assert not native.pages
    pool.release(writer.requests["r"][0].reserved)
    assert not pool.references


def test_packed_graph_rejects_changed_output_and_restores_scope_after_failure():
    native = Mock()
    runtime = packed.PackedGetRuntime(native, "gather", owns_native=True)
    graph = runtime.graph_resources()
    stream = Mock()
    args = (
        torch.ones(1),
        torch.ones(1),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.tensor([1]),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros((1, 656), dtype=torch.uint8),
    )
    with patch.object(torch, "npu", NS(current_stream=lambda: stream), create=True):
        with graph.prepare(stream):
            runtime.batch_get(*args)
        with pytest.raises(RuntimeError, match="changed output storage"), graph.capture(stream):
            runtime.batch_get(*args[:-1], args[-1].clone())
    assert runtime.active_graph is None
    graph.close(discard_result=True)
    native.end_get_graph.assert_called_once()


def test_shared_graph_failure_cleanup_visits_all_owners_before_retry():
    adapter = helpers.adapter_module.KVAFAdapter.__new__(helpers.adapter_module.KVAFAdapter)
    adapter.graph_capture_failed = True
    adapter.graph_get_runtimes = {}
    adapter.prefill_runtimes = {}
    adapter.packed_groups = ((0, 1, 2, 3),)
    adapter.runtimes = {}
    first, second = Mock(), Mock()
    adapter.graph_resources = [first, second]
    marked = set()

    def close(name, **kwargs):
        assert kwargs["discard_result"]
        marked.add(name)
        if len(marked) < 2:
            raise RuntimeError("other graph node still owns shared resources")

    first.close.side_effect = lambda **kw: close("first", **kw)
    second.close.side_effect = lambda **kw: close("second", **kw)
    adapter.close_graph_resources()
    assert not adapter.graph_resources
    assert second.close.call_count == 2
    assert first.close.call_count == 1


def test_shared_gather_status_drains_eager_and_checks_each_graph_on_its_stream():
    runtime_module = importlib.import_module(f"{package}.runtime")
    native = Mock()
    streams = [object(), object()]
    wrappers = []
    for stream, lease in zip(streams, [11, 12]):
        wrapper = runtime_module.AICPURuntime.__new__(runtime_module.AICPURuntime)
        wrapper.native = packed.PackedGetRuntime(native, "gather", owns_native=False)
        wrapper.submitted = True
        wrapper.stream = stream
        wrapper.graph_owners = [NS(leases=[lease])]
        wrapper.pending_graph_replays = None
        wrappers.append(wrapper)

    def check(*, stream, graph_lease, execution):
        assert stream is streams[graph_lease - 11]
        assert execution == "gather"

    native.check_batch_get_status.side_effect = check
    for wrapper in wrappers:
        wrapper.check_status()
    assert native.drain_get.call_count == 2
    assert native.check_batch_get_status.call_count == 2


def test_pd_prefetch_checks_only_pending_graph_replays_on_their_completion():
    runtime_module = importlib.import_module(f"{package}.runtime")
    execution = Mock()
    prefetch_stream = execution.prefetch_stream
    replay_stream = object()
    npu = NS(
        Stream=Mock(return_value=prefetch_stream),
        Event=Mock(side_effect=Mock),
        current_stream=Mock(return_value=replay_stream),
    )
    with patch.object(torch, "npu", npu, create=True):
        wrapper = runtime_module.AICPURuntime(
            packed.PackedGetRuntime(execution.native, "gather", owns_native=False), "cpu", 1
        )
        wrapper.submitted = True
        unused = wrapper.graph_resources()
        unused.leases.append(11)
        wrapper.graph_replay_callback(unused)
        used = wrapper.graph_resources()
        used.leases.extend((21, 22))
        record_replay = wrapper.graph_replay_callback(used)

        # Capture has registered both graphs but has executed neither of them.
        wrapper.check_status()
        assert execution.mock_calls == [call.native.drain_get()]
        execution.reset_mock()
        descriptor = NS(num_tokens=8, num_reqs=2)
        record_replay(descriptor)
        done = wrapper.pending_graph_replays[used][0]
        done.record.assert_called_once_with(replay_stream)
        wrapper.check_status()
        wrapper.check_status()  # A release alone cannot make a graph pending again.
        assert execution.mock_calls == [
            call.native.drain_get(),
            call.prefetch_stream.wait_event(done),
            call.native.check_batch_get_status(execution="gather", stream=prefetch_stream, graph_lease=21),
            call.native.check_batch_get_status(execution="gather", stream=prefetch_stream, graph_lease=22),
            call.native.drain_get(),
        ]
        assert wrapper.pending_graph_replays == {}

        # A previously checked graph can be replayed again. For a known replay,
        # "not replayed" is a completion failure and must keep the graph pending.
        record_replay(descriptor)
        execution.native.check_batch_get_status.side_effect = ValueError("Gather graph has not been replayed")
        with pytest.raises(RuntimeError, match=r"replay=2 node=0 lease=21 .*has not been replayed"):
            wrapper.check_status()
        assert used in wrapper.pending_graph_replays


def test_prefill_seed_reads_each_packed_follower_lane():
    policy_module = importlib.import_module(f"{package}.cache_policy")
    writer, put_policy, native, data = fixture()
    for _, addresses, jobs in writer._execute_put(put_policy, writer._prepare_put(put_policy, {"r": 256}), "prefill"):
        writer._publish_result(addresses, jobs)

    prefix_cache = helpers.load_prefix_module()
    archive = prefix_cache.RequestSnapshotStore(writer)
    archive.retain_pages("r", {0: 10, 1: 11})
    archive.borrow_pages("replay", (10, 11))
    original = writer.requests["r"]
    replay = writer.requests["replay"]
    assert [layer.addresses for layer in replay] == [layer.addresses for layer in original]

    # The native prefill route uses the same packed DDR session and offset stride.
    reader = packed.PackedGetRuntime(native, "direct", owns_native=False)
    writer.prefill_runtimes = dict.fromkeys(writer.runtimes, reader)
    hbm_layout = importlib.import_module(f"{package}.hbm_layout")
    hbm = hbm_layout.HBMLayout([1] * 4, [(0, 1, 2, 3)], 512, 128, "cpu")
    outputs, lanes = zip(*(hbm.get_target(i, shared_registration=i > 0) for i in range(4)))
    tokens = torch.arange(256, dtype=torch.int32)
    policy = NS(
        writer=writer,
        pool=NS(device="cpu"),
        hbm=hbm,
        group_sizes=[1] * 4,
        get_outputs=outputs,
        get_output_lanes=lanes,
        context_indices=tokens // 128,
        context_offsets_by_width={1: tokens % 128 * 656},
        context_destinations=tokens,
        _prefill_runtime=lambda key: writer.prefill_runtimes[key],
        _hbm_binding=lambda _: (False, (2, 1)),
        traffic_trace=Mock(),
    )
    policy._prefill_get = policy_module.KVCachePolicy._prefill_get.__get__(policy)
    for layer, layer_state in enumerate(replay):
        policy_module.KVCachePolicy._seed(policy, layer, 0, layer_state, 128, 256, req_id="replay", destination_start=0)
    assert [c.args[2] for c in policy.traffic_trace.eager.call_args_list] == [128 * 656] * 4
    actual = hbm.buffers[0].view(torch.uint8).view(-1, 656)[256 * 4 : 384 * 4]
    torch.testing.assert_close(actual, data[128 * 4 : 256 * 4])
