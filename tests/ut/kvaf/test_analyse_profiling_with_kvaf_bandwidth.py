# SPDX-License-Identifier: Apache-2.0
"""Exercise host/device correlation with reused graph task IDs, without CANN."""

import csv
import gzip
import json

import pytest

from scripts.analyse_profiling_with_kvaf_bandwidth import annotate_capture, run


def task(name, ts, duration, connection=100, tid=9):
    return dict(
        name=name,
        ph="X",
        pid=17,
        tid=tid,
        ts=str(ts),
        dur=duration,
        args={"Model Id": 63, "connection_id": connection},
    )


def graph(step, base):
    return [
        task(f"kvaf: traffic {step}", base, 4),
        task("AscendCL@aclmdlRIExecuteAsync", base + 1, 1, step),
        task("MODEL_EXECUTE", base + 5, 1, step),
        task("MODEL_WAIT_COMPLETE", base + 7, 100, step),
        task("lifetch_v2_0", base + 8, 40, tid=120),
        task("KvafAicpuGatherReadExecutionV5", base + 50, 20, tid=119),
    ]


def capture(step):
    return dict(
        pid=17,
        backend="li_fetch",
        owners=[[2, 3]],
        token_bytes=[656],
        frames=[dict(step=step, tokens=[100], fetch_us=[10])],
        puts=[],
    )


def test_multiple_captures_update_in_place_and_match_replay(tmp_path):
    for step in (7, 70):
        folder = tmp_path / str(step)
        folder.mkdir()
        record = capture(step)
        record["frames"].append(dict(step=step + 1, tokens=[0]))
        (tmp_path / f"kvaf_traffic_17_{step}.json").write_text(json.dumps(record))
        events = graph(step, 0) + graph(step + 1, 200)
        (folder / "trace_view.json").write_text(json.dumps(dict(traceEvents=events[::-1])))
    run(tmp_path)
    for step in (7, 70):
        folder = tmp_path / str(step)
        assert list(folder.iterdir()) == [folder / "trace_view.json"]
        annotated = json.loads((folder / "trace_view.json").read_text())["traceEvents"][::-1]
        owner, follower = annotated[4]["args"], annotated[5]["args"]
        assert owner["layer"] == 2 and owner["step"] == step
        assert owner["effective_BW(GB/s)"] == 1.64 and owner["fetch_BW(GB/s)"] == 6.56
        assert follower["layer"] == 3 and follower["size(Byte)"] == 65600 and "fetch_us" not in follower
        assert annotated[-1]["args"]["size(Byte)"] == 0


@pytest.mark.parametrize("compressed", [False, True])
def test_rerun_keeps_format_and_only_removes_identical_legacy_copy(tmp_path, compressed):
    path = tmp_path / ("trace_view.json.gz" if compressed else "trace_view.json")
    opener = gzip.open if compressed else open
    with opener(path, "wt") as dst:
        json.dump(graph(7, 0), dst)
    path.chmod(0o640)
    sidecar = tmp_path / "kvaf_traffic_17_1.json"
    sidecar.write_text(json.dumps(capture(7)))
    run(tmp_path)
    with opener(path, "rb") as src:
        first = src.read()
    legacy = tmp_path / "trace_view_kvaf.json"
    legacy.write_bytes(first)
    run(tmp_path)
    with opener(path, "rb") as src:
        assert src.read() == first
    assert path.stat().st_mode & 0o777 == 0o640
    assert set(tmp_path.iterdir()) == {path, sidecar}
    legacy.write_bytes(first)
    record = capture(7)
    record["frames"][0]["tokens"] = [0]
    sidecar.write_text(json.dumps(record))
    run(tmp_path)
    with opener(path, "rt") as src:
        args = json.load(src)[4]["args"]
    assert args["size(Byte)"] == 0 and "fetch_us" not in args and "fetch_BW(GB/s)" not in args
    assert legacy.read_bytes() == first


def test_incomplete_write_preserves_original(tmp_path, monkeypatch):
    path = tmp_path / "trace_view.json"
    original = json.dumps(graph(7, 0))
    path.write_text(original)
    sidecar = tmp_path / "kvaf_traffic_17_1.json"
    sidecar.write_text(json.dumps(capture(7)))

    def interrupted(data, dst, **kwargs):
        dst.write("[")
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", interrupted)
    with pytest.raises(OSError, match="disk full"):
        run(tmp_path)
    assert path.read_text() == original
    assert set(tmp_path.iterdir()) == {path, sidecar}


def test_packed_get_and_background_put():
    record = capture(3)
    record.update(backend="batch_get", owners=[[2]], token_bytes=[2624])
    record["puts"] = [dict(start_ns=1000, end_ns=40000, tid=77, layer=2, bytes=335872)]
    events = graph(3, 0)[:4] + [
        task("KvafExecuteBatchGetAivKernelV3", 10, 10),
        task("AscendCL@aclrtLaunchKernelWithHostArgs", 2, 1, 66, tid=77),
        task("KvafExecuteBatchPutAivKernelV2", 5, 20, 66),
        task("AscendCL@aclrtLaunchKernelWithHostArgs", 2, 1, 77, tid=88),
        task("KvafExecuteBatchPutAivKernelV2", 5, 20, 77),
    ]
    annotate_capture(events, [record])
    assert events[4]["args"]["size(Byte)"] == 262400 and "fetch_us" not in events[4]["args"]
    assert events[6]["args"]["effective_BW(GB/s)"] == 16.7936
    assert "size(Byte)" not in events[-1]["args"]
    record["puts"] *= 2
    with pytest.raises(ValueError, match="same kernel"):
        annotate_capture(events, [record])


def test_same_name_gather_uses_model_order_and_rejects_duplicate_frame():
    record = capture(3)
    record["backend"] = "batch_get"
    events = graph(3, 0)
    events[-2]["name"] = events[-1]["name"]
    events.append(task("AscendCL@aclmdlRIExecuteAsync", 1, 1, 99, tid=555))
    annotate_capture(events, [record])
    assert [e["args"]["layer"] for e in events[4:6]] == [2, 3]
    record["frames"] *= 2
    with pytest.raises(ValueError, match="same graph"):
        annotate_capture(events, [record])


def test_truncated_capture_and_duplicate_sidecar_are_rejected():
    events = graph(3, 0)
    with pytest.raises(ValueError, match="unambiguous"):
        annotate_capture(events[:-1], [capture(3)])
    with pytest.raises(ValueError, match="sidecar"):
        annotate_capture(events, [capture(3), capture(3)])
    assert "size(Byte)" not in events[4]["args"]


def test_prefill_async_get_uses_launch_correlation_outside_host_window():
    events = [
        dict(task("forward", 1, 40), cat="cpu_op"),
        task("AscendCL@aclrtLaunchKernelWithHostArgs", 2, 1, 66),
        task("KvafExecuteBatchGetAivKernelV3", 22, 10, 66),
    ]
    record = capture(6)
    record.update(frames=[], gets=[dict(start_ns=1000, end_ns=3500, tid=9, layer=5, bytes=65600)])
    annotate_capture(events, [record])
    assert events[-1]["args"]["effective_BW(GB/s)"] == 6.56


def test_export_lifetch_stages_and_rounds(tmp_path, capsys):
    folder = tmp_path / "dp2_test_ascend_pt"
    folder.mkdir()
    record = capture(7)
    frame = record["frames"][0]
    frame.update(
        config=dict(backend="aiv_gather", batch=8, bpr=4, score_aics=23, post_aivs=16, fetch_aivs=2),
        stages=[
            dict(
                score_us=20,
                post_first_us=14,
                post_last_us=26,
                fetch_start_us=15,
                fetch_end_us=25,
                post_lag_us=2,
                topk_us=3,
                lidu_us=4,
                post_finish_us=1,
                rounds=[[0, 0, 9, 14], [1, 8, 20, 26]],
            )
        ],
    )
    record["frames"].append(dict(frame, step=8, tokens=[0], fetch_us=[None]))
    (tmp_path / "kvaf_traffic_17_7.json").write_text(json.dumps(record))
    path = folder / "trace_view.json"
    path.write_text(json.dumps(graph(7, 0) + graph(8, 200)))
    run(tmp_path)
    run(tmp_path)
    text = capsys.readouterr().out
    assert "ScoreEndDelta" in text
    assert "PostGap" in text and "backend=aiv_gather" in text and "2 calls" in text
    events = json.loads(path.read_text())
    assert events[4]["args"]["cq_gap_us"] == -1
    assert "score_us" not in events[5]["args"]
    with (tmp_path / "lifetch_v2_stages.csv").open() as src:
        first, zero = csv.DictReader(src)
    assert first["dp"] == "2" and first["layer"] == "2" and first["post_gap_us"] == "6"
    assert zero["score_us"] == "20" and not zero["fetch_end_us"] and not zero["cq_gap_us"]
    with (tmp_path / "lifetch_v2_rounds.csv").open() as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 4 and rows[1]["bpr_round"] == "1" and rows[1]["post_end_us"] == "26"
