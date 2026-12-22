# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
from pathlib import Path

import pytest

from scripts import kvaf_cpu_affinity as affinity


def make_node(root, node, first, count):
    path = root / "node" / f"node{node}"
    path.mkdir(parents=True)
    (path / "cpulist").write_text(f"{first}-{first + count - 1}")
    for cpu in range(first, first + count):
        topology = root / "cpu" / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(f"{cpu & ~1},{cpu | 1}")


def test_eight_services_share_four_nodes(tmp_path):
    for node in range(4):
        make_node(tmp_path, node, node * 96, 96)
    nodes = ["2", "3", "2", "3", "0", "1", "0", "1"]
    masks = affinity.plan(nodes, 8, set(range(384)), tmp_path)
    assert masks == [set(range(i, i + 16)) for i in (256, 352, 272, 368, 64, 160, 80, 176)]
    assert affinity.cpu_list(masks[0]) == "256-271"


def test_limited_cpuset_and_numa_reset(tmp_path):
    make_node(tmp_path, 0, 0, 8)
    allowed = {0, 2, 3, 5, 6, 7}
    assert affinity.cpu_ids(affinity.cpu_list(allowed)) == allowed
    assert affinity.plan(["0", "0"], 1, allowed, tmp_path) == [{5}, {6, 7}]
    assert affinity.plan(["0"], None, allowed, tmp_path) == [allowed]
    with pytest.raises(ValueError, match="only 4 allowed"):
        affinity.plan(["0", "0"], 3, allowed, tmp_path)
    with pytest.raises(ValueError, match="known CPU NUMA"):
        affinity.plan(["-"], 1, allowed, tmp_path)


def test_live_pin_checks_all_processes_and_rolls_back(tmp_path, monkeypatch):
    binary = tmp_path / "kvaf_cpu_service"
    binary.touch()
    routes = [{"PORT": "28880", "PID": "10"}, {"PORT": "28883", "PID": "20"}]
    original = {}
    for row in routes:
        proc = tmp_path / row["PID"]
        for tid in (int(row["PID"]), int(row["PID"]) + 1):
            (proc / "task" / str(tid)).mkdir(parents=True)
            original[tid] = {0, 1, 2, 3}
        (proc / "exe").symlink_to(binary)
        (proc / "cmdline").write_bytes(b"kvaf_cpu_service\0--port\0" + row["PORT"].encode() + b"\0")
    current = original.copy()
    monkeypatch.setattr(os, "sched_getaffinity", current.__getitem__, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", current.__setitem__, raising=False)
    masks = [{0, 1}, {2, 3}]
    with pytest.raises(ValueError, match="port 28884"):
        affinity.apply_live([routes[0], dict(routes[1], PORT="28884")], masks, binary, tmp_path)
    assert current == original

    def fail(tid, mask):
        if tid == 20:
            raise PermissionError
        current[tid] = mask

    monkeypatch.setattr(os, "sched_setaffinity", fail)
    with pytest.raises(PermissionError):
        affinity.apply_live(routes, masks, binary, tmp_path)
    assert current == original
    monkeypatch.setattr(os, "sched_setaffinity", current.__setitem__)
    affinity.apply_live(routes, masks, binary, tmp_path)
    assert current == {10: {0, 1}, 11: {0, 1}, 20: {2, 3}, 21: {2, 3}}


def test_bad_pin_option_fails_before_start():
    script = Path(__file__).resolve().parents[3] / "scripts/start_cpu_services.sh"
    result = subprocess.run(["bash", script, "thp", "--pin-cores", "0"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "--pin-cores" in result.stderr
