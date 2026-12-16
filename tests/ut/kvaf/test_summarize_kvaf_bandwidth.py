# SPDX-License-Identifier: Apache-2.0
import gzip
import json
import sqlite3
from contextlib import closing

import pytest

from scripts import summarize_kvaf_bandwidth as summary
from tests.ut.kvaf.test_analyse_profiling_with_kvaf_bandwidth import annotate_capture, capture, graph, task


def test_aligned_replays_and_separate_captures(tmp_path, capsys):
    # Different local generations, one leading round on DP0, one missing in the middle on DP1.
    for series in range(2):
        for dp, rounds in enumerate(((0, 1, 2, 3), (1, 3))):
            folder = tmp_path / f"dp{dp}_pp0_{series}_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
            folder.mkdir(parents=True)
            events = []
            for idx in rounds:
                step = dp * 100 + series * 10 + idx
                base = 10**15 + series * 1000000 + idx * 30000 + dp * 500
                batch = graph(step, base)
                annotate_capture(batch, [capture(step)])
                events.extend(batch)
            (folder / "trace_view.json").write_text(json.dumps({"traceEvents": events[::-1]}))
            (folder / "trace_view_kvaf.json").write_text("should not be read")
            (folder / "kernel_details.csv").write_text(
                'Model ID,Name,Input Shapes\n63,KvQuantSparseFlashAttention,"64,64,576;a;b;c;;;16,92;16;16"\n'
            )
    summary.run(tmp_path)
    out = capsys.readouterr().out
    assert out.count("graph BS/Q=16/Q4") == 2
    assert out.count("0:4 1:2 | aligned=2") == 2
    assert out.count("Payload=8/8 zero=0 Fetch timing=4/4") == 2
    assert "step=102 " not in out
    assert "step=2 " not in out
    assert "Fetch (0,0.5]MB n=4 p50/p99 us=10.00/10.00 GB/s=6.56" in out
    assert "Gather (0,0.5]MB n=4 p50/p99 us=20.00/20.00 GB/s=3.28" in out


def test_in_memory_annotation_and_unlabelled_trace(tmp_path, capsys):
    folder = tmp_path / "dp7_ascend_pt"
    folder.mkdir()
    events = graph(5, 0) + graph(7, 20000)
    path = folder / "trace_view.json.gz"
    path.write_bytes(gzip.compress(json.dumps(events).encode()))
    summary.run(tmp_path)
    out = capsys.readouterr().out
    assert "Payload=0/4" in out and "WARNING" in out
    record = capture(5)
    record["frames"].extend([dict(step=7, tokens=[0])])
    record["frames"][0]["fetch_us"] = [41]  # Exceeds the whole kernel.
    (tmp_path / "kvaf_traffic_17_1.json").write_text(json.dumps(record))
    summary.run(tmp_path)
    assert "Payload=4/4 zero=2 Fetch timing=0/1" in capsys.readouterr().out
    assert list(folder.iterdir()) == [path]


def test_main_wait_proxy_and_weighted_bw():
    tasks = [
        task("MlaPrologV3", 1, 1),
        task("EVENT WAIT", 2, 7),
        task("EVENT RECORD", 9, 1),
        task("ConcatD", 10, 1),
        task("EVENT WAIT", 11, 10, tid=15),
        task("ConcatD", 22, 1, tid=15),
    ]
    assert summary.main_waits(tasks) == {0: 7}
    assert summary.bandwidth([(20000, 10), (30000, 30), (0, 10), (None, 50)]) == "1.00"
    assert summary.bandwidth([(0, 20)]) == "-"


def test_empty_profile(tmp_path):
    with pytest.raises(ValueError, match="No FULL"):
        summary.run(tmp_path)


def test_check_exact_raw_timestamps_and_camel_case(tmp_path, capsys):
    folder = tmp_path / "dp0_ascend_pt"
    folder.mkdir()
    events = graph(23, 10**15)
    for event in events:
        event["ts"] += ".654"
        event["args"] = {"modelId": 57, "connectionId": event["args"]["connection_id"], "taskId": 68709}
    (folder / "trace_view.json").write_text(json.dumps(events))
    (tmp_path / "kvaf_traffic_17_1.json").write_text(json.dumps(capture(23)))
    start_ns = 10**18 + 8654
    summary.run(tmp_path, [start_ns, start_ns + 42000, 0])
    out = capsys.readouterr().out
    assert f"CHECK {start_ns} delta_ns=0 DP0 lifetch_v2_0" in out
    assert "model=57 task=68709 stream=120 on_disk_BW=False" in out
    assert "size(Byte)=65600 effective_BW(GB/s)=1.64 fetch_us=10 fetch_BW(GB/s)=6.56" in out
    assert f"CHECK {start_ns + 42000} delta_ns=0 DP0 KvafAicpuGatherReadExecutionV5" in out
    assert "CHECK 0: no KVAF read" in out
    annotate_capture(events, [capture(23)])
    (folder / "trace_view.json").write_text(json.dumps(events))
    summary.run(tmp_path, [start_ns])
    assert "on_disk_BW=True step=23" in capsys.readouterr().out


def test_read_only_merged_db(tmp_path, capsys):
    folder = tmp_path / "dp2_ascend_pt"
    folder.mkdir()
    path = folder / "ascend_pytorch_profiler_2.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE STRING_IDS(id,value);
            CREATE TABLE TASK(startNs,endNs,streamId,connectionId,modelId,taskId,globalTaskId,taskType);
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId,name,opType);
            CREATE TABLE PYTORCH_API(startNs,endNs,globalTid,name,connectionId);
            CREATE TABLE CANN_API(startNs,endNs,globalTid,name,connectionId);
            INSERT INTO STRING_IDS VALUES (1,'MODEL_EXECUTE'),(2,'MODEL_WAIT_COMPLETE'),(3,'lifetch_v2_0'),
                (4,'KvafAicpuGatherReadExecutionV5'),(5,'kvaf: traffic 23'),(6,'aclmdlRIExecuteAsync');
            INSERT INTO TASK VALUES (5000,6000,9,23,57,11,11,1),(7000,107000,9,23,57,12,12,2),
                (8000,48000,120,4,57,13,13,0),(50000,70000,119,4,57,14,14,0);
            INSERT INTO COMPUTE_TASK_INFO VALUES (13,3,3),(14,4,4);
            INSERT INTO PYTORCH_API VALUES ('0','4000',17<<32|9,5,NULL);
            INSERT INTO CANN_API VALUES (1000,2000,17<<32|9,6,23);
        """)
    (tmp_path / "kvaf_traffic_17_1.json").write_text(json.dumps(capture(23)))
    before = path.read_bytes()
    summary.run(tmp_path, [8000])
    out = capsys.readouterr().out
    assert "on_disk_BW=0" in out and "in-memory graphs 1/1" in out
    assert "Payload=2/2 zero=0 Fetch timing=1/1" in out
    assert "CHECK 8000 delta_ns=0 DP2 lifetch_v2_0" in out
    assert path.read_bytes() == before
