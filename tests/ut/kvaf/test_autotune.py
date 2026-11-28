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


def test_other_rank_failure_rejects_candidate_and_closes_before_next(tmp_path):
    events = []

    class FakeCandidate:
        def __init__(self, spec, directory):
            self.spec, self.directory = spec, directory

        def start(self):
            self.directory.mkdir(parents=True)
            events.append(("start", self.spec["backend"]))

        def poll(self, name):
            events.append((name, self.spec["backend"]))
            backend = self.spec["backend"]
            small = name.startswith("bs1-")
            fastest = "ubmem" if small else "gather_read"
            return {"mean_us": 10 if backend == fastest else 20}

        def close(self):
            events.append(("close", self.spec["backend"]))

    def gather(value):
        if "error" in value and events[-1] == ("bs1-656-128-ready.json", "aiv"):
            return [value, {"error": "peer backend unsupported"}]
        return [value, value]

    adapter = SimpleNamespace(
        runtime_keys={("main",): (656, 128), ("follower",): (2624, 128, "gather_read")},
        max_get_requests=131072,
        device_id=0,
        is_autotune_reporter=True,
        cpu_address="localhost:28999",
        config=SimpleNamespace(
            transport="urma",
            build_dir="/sdk",
            hot_tokens=16384,
            abc_tokens=lambda q: 384,
            autotune_backends=("aiv", "ubmem", "gather_read"),
        ),
        log_path=tmp_path / "worker.log",
    )
    with patch.object(autotune, "Candidate", FakeCandidate):
        measurements = autotune.tune(adapter, (1, 3, 16), 131328, gather)
        assert {size: autotune.choose(rows) for size, rows in measurements.items()} == {
            1: "ubmem",
            3: "gather_read",
            16: "gather_read",
        }
    assert not any(event == ("bs1-656-128-sample-0.json", "aiv") for event in events)
    assert events.index(("close", "aiv")) < events.index(("start", "ubmem"))
    assert events.count(("start", "ubmem")) == 1
    assert not any(backend == "cpu_push_scatter" for _, backend in events)
    assert not any("2624" in event for event, _ in events)
    for size in (1, 3, 16):
        assert (f"bs{size}-656-128-result.json", "ubmem") in events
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
    assert config.autotune_backends == ("gather_read", "aiv")
    assert KVAFConfig().autotune_backends is None


@pytest.mark.parametrize("candidates", [[], "aiv", ["auto"], ["aiv", "aiv"], [None]])
def test_autotune_backend_config_rejects_invalid_candidates(candidates):
    with pytest.raises(ValueError, match="autotune_backends"):
        KVAFConfig.from_dict({"autotune_backends": candidates})
