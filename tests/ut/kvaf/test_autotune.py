# SPDX-License-Identifier: Apache-2.0
"""CPU tests for coordinated candidate failure, scoring, and deployment."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from .test_adapter import KVAFConfig

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/kvaf/autotune.py"
spec = importlib.util.spec_from_file_location("autotune_under_test", SOURCE)
autotune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(autotune)


def test_score_uses_slowest_card_not_fastest_or_average():
    results = {
        "aiv": [{"mean_us": 1}, {"mean_us": 100}],
        "ubmem": [{"mean_us": 60}, {"mean_us": 60}],
        "gather_read": [{"mean_us": 0, "error": "unsupported"}, {"mean_us": 1}],
    }
    assert autotune.choose(results) == "ubmem"


def test_workload_uses_topk_misses_not_five_percent_of_history():
    spec = autotune.workload(16, 131328, 656, 128)
    assert spec["count"] == 16 * 410
    assert spec["capacity"] == 16 * 4 * 2048
    assert spec["history"] == 131328
    assert autotune.workload(2, 1024, 2624, 128)["count"] == 2 * 52


def test_all_failed_reports_explicit_error():
    with pytest.raises(RuntimeError, match="no backend passed"):
        autotune.choose({"aiv": [{"error": "unsupported"}]})


@pytest.mark.parametrize("extra", [(), ("aiv_gather",), ("aiv_scatter",), ("aiv_gather_scatter",), ("aicpu_scatter",)])
def test_other_rank_failure_rejects_candidate_and_closes_before_next(tmp_path, extra):
    events = []

    class FakeCandidate:
        def __init__(self, spec, directory):
            assert all(case["acl_graph"] == bool(extra) and case["decode"] == "batch_get" for case in spec["cases"])
            self.spec, self.directory = spec, directory

        def start(self):
            self.directory.mkdir(parents=True)
            events.append(("start", self.spec["backend"]))

        def poll(self, name):
            events.append((name, self.spec["backend"]))
            backend = self.spec["backend"]
            small = name.startswith("bs1-")
            fastest = "ubmem_direct" if small else "aicpu_gather"
            return {"mean_us": 10 if backend == fastest else 20}

        def close(self):
            events.append(("close", self.spec["backend"]))

    def gather(value):
        if "error" in value and events[-1] == ("bs1-656-128-ready.json", "aiv_direct"):
            return [value, {"error": "peer backend unsupported"}]
        return [value, value]

    adapter = SimpleNamespace(
        runtime_keys={("main",): (656, 128), ("follower",): (2624, 128, "gather_read")},
        max_get_requests=131072,
        device_id=0,
        is_autotune_reporter=True,
        cpu_address="localhost:28999",
        config=SimpleNamespace(
            build_dir="/sdk",
            max_hot_tokens=16384,
            abc_tokens=lambda q: 384,
            autotune_backends=("aiv_direct", "ubmem_direct", "aicpu_gather", *extra),
        ),
        log_path=tmp_path / "worker.log",
    )
    with patch.object(autotune, "Candidate", FakeCandidate):
        measurements = autotune.tune(adapter, (1, 3, 16), 131328, gather)
        assert {size: autotune.choose(rows) for size, rows in measurements.items()} == {
            1: "ubmem_direct",
            3: "aicpu_gather",
            16: "aicpu_gather",
        }
    assert not any(event == ("bs1-656-128-sample-0.json", "aiv_direct") for event in events)
    assert events.index(("close", "aiv_direct")) < events.index(("start", "ubmem_direct"))
    assert events.count(("start", "ubmem_direct")) == 1
    assert {name for action, name in events if action == "start"} == set(adapter.config.autotune_backends)
    assert not any("2624" in event for event, _ in events)
    for size in (1, 3, 16):
        assert (f"bs{size}-656-128-result.json", "ubmem_direct") in events
    assert not any(event.startswith(("bs2-", "bs4-", "bs8-")) for event, _ in events)
    assert (tmp_path / "worker-autotune/summary.json").exists()


@pytest.mark.parametrize("block", [128, 512])
def test_bs1_reads_across_all_max_batch_ddr_chunks_without_hitting_padding(block):
    history = 131328
    maximum = autotune.workload(24, history, 656, block)
    count = autotune.workload(1, history, 656, block)["count"]
    spread, slots = autotune.spread_tokens(torch, maximum)
    positions = autotune.sample_positions(torch, count, len(spread), torch.Generator().manual_seed(2026))
    selected = spread[positions]
    chunk = slots // 24 * block
    assert set((selected // chunk).tolist()) == set(range(24))
    assert torch.all(selected % chunk < history)
    assert len(selected.unique()) == count
    pages, indices = torch.unique(spread // block, sorted=True, return_inverse=True)
    torch.testing.assert_close(pages[indices[positions]], selected // block)
    assert pages.numel() < slots


def test_autotune_backend_config_preserves_order():
    config = KVAFConfig.from_dict({"autotune_backends": ["gather_read", "aiv"]})
    assert config.autotune_backends == ("aicpu_gather", "aiv_direct")
    assert KVAFConfig().autotune_backends is None


@pytest.mark.parametrize("candidates", [[], "aiv", ["auto"], ["aiv", "aiv"], ["aiv", "aiv_direct"], [None]])
def test_autotune_backend_config_rejects_invalid_candidates(candidates):
    with pytest.raises(ValueError, match="autotune_backends"):
        KVAFConfig.from_dict({"autotune_backends": candidates})


def test_decode_transport_contract():
    assert KVAFConfig(batch_get_backend="ubmem").main_transport == "ubmem_direct"
    assert KVAFConfig(decode_backend="li_fetch", batch_get_backend="auto").main_transport is None
    assert KVAFConfig(decode_backend="li_fetch", transport_backend="aiv_gather").main_transport == "aiv_gather"
    assert autotune.supported_backends("li_fetch") == ("aiv_direct", "aiv_gather")
    with pytest.raises(ValueError, match="only"):
        KVAFConfig(batch_get_backend="auto", transport_backend="aiv")
    for decode, backend in [
        ("li_fetch", "ubmem"),
        ("li_fetch", "gather_read"),
        ("li_fetch", "aiv_scatter"),
        ("batch_get", "unknown"),
    ]:
        with pytest.raises(ValueError, match="transport_backend"):
            KVAFConfig(decode_backend=decode, transport_backend=backend)
        with pytest.raises(ValueError, match="autotune_backends"):
            KVAFConfig(decode_backend=decode, transport_backend="auto", autotune_backends=[backend])


@pytest.mark.parametrize(
    "name, transport, executor, algorithm, kernel",
    [
        ("aiv_direct", "urma", "aiv", "direct", "execute"),
        ("ubmem_direct", "ubmem", "aiv", "direct", "execute"),
        ("aicpu_gather", "urma", "aicpu", "gather", None),
        ("aicpu_scatter", "urma", "aicpu", "scatter", None),
        ("aiv_gather", "urma", "aiv", "gather", "gather"),
        ("aiv_scatter", "urma", "aiv", "scatter", "scatter"),
        ("aiv_gather_scatter", "urma", "aiv", "gather_scatter", "scatter"),
    ],
)
def test_batch_get_transport_resources(name, transport, executor, algorithm, kernel):
    assert KVAFConfig(transport_backend=name).main_transport == name
    assert name in autotune.supported_backends("batch_get")
    sdk = SimpleNamespace(GetExecutionConfig=lambda *args: args, ExecutionResources=dict)
    execution, resources = autotune.execution_options(sdk, name, "/sdk")
    assert execution == (transport, executor, algorithm)
    if kernel:
        assert resources["kernel_path"] == f"/sdk/bin/kvaf_{kernel}_batch_get_kernels.o"
    else:
        assert "kernel_path" not in resources
    assert resources.keys() <= {"kernel_path"}


def test_gather_cores_are_scoped_to_lifetch():
    sdk = SimpleNamespace(GetExecutionConfig=lambda *args: args, ExecutionResources=dict)
    with patch("kvip.adapters.vllm.lifetch_v2.GATHER_FETCH_AIVS", 3):
        _, fused = autotune.execution_options(sdk, "aiv_gather", "/sdk", decode="li_fetch")
        _, native = autotune.execution_options(sdk, "aiv_gather", "/sdk")
        assert fused == dict(native, cores=3)
        assert "cores" not in native
