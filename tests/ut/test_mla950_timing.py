# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for MlaPrologV3 trace extraction and paired decode measurements."""

import csv
import gzip
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.mla950 import measure, timing  # noqa: E402


class TimingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"

    def profile(self, filename, rows):
        path = self.root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
        return path

    def run_cli(self, *args, fails=False):
        with (
            patch("sys.argv", ["timing.py", str(self.root), "--out", str(self.out), *args]),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            if fails:
                with self.assertRaises(SystemExit) as err:
                    timing.main()
                self.assertNotEqual(err.exception.code, 0)
            else:
                timing.main()

    def table(self, filename):
        with (self.out / filename).open() as f:
            return list(csv.DictReader(f))

    def test_msprof_precise_order_dedup_grouping_and_skip(self):
        rows = [
            [
                "Device_id",
                "Op Name",
                "OP Type",
                "Task Start Time(us)",
                "Task Duration(us)",
                "Task Type",
                "Input Shapes",
                "Stream ID",
                "Model ID",
                "Task ID",
            ],
            *[
                [
                    3,
                    "wrapper",
                    "MlaPrologV3",
                    "1795789059955729.00" + str(i),
                    d,
                    "MIX_AIC",
                    "128,6144;128,192",
                    7,
                    63,
                    42,
                ]
                for i, d in [(2, 10), (1, 999), (3, 30)]
            ],
            [3, "MlaPrologV3", "", 2, 666, "AI_CPU", "128,6144;128,192", 7, 63, 43],
            [3, "MlaPrologV3", "", 3, 555, "AI_CORE", "64,6144", 7, 63, 44],
        ]
        self.profile("rank_0/op_summary_a.csv", rows)
        self.profile("rank_0/op_summary_b.csv", rows)
        self.profile("rank_1/op_summary_a.csv", rows)
        self.run_cli("--skip", "1", "--require", "stock")
        summary = self.table("summary.csv")
        self.assertEqual([r["rank"] for r in summary], ["0", "1"])
        for group in summary:
            self.assertEqual(group["count"], "2")
            self.assertEqual(group["input_shapes"], "128,6144;128,192")
            self.assertEqual([Decimal(group[k]) for k in ("p50_us", "p95_us", "mean_us", "total_us")], [20, 29, 20, 40])
        self.assertEqual([r["duration_us"] for r in self.table("samples.csv")], ["10", "30"] * 2)

    def test_names_precedence_and_source(self):
        data = [
            ["Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Device_id"],
            ["MlaPrologV3Opt_668985693be6d3d62e75f6db9e72dfc4_3933793_mix_aic", "", "MIX_AIC", 1, 9, 3],
            ["aclnnInnerMlaPrologV3_MlaPrologV3", "MlaPrologV3", "MIX_AIC", 2, 21, 3],
            ["mla_prolog_v3_opt", "", "MIX_AIC", 3, 15, 3],
            ["MlaPrologV3Opt", "MlaPrologV3Opt", "AI_CPU", 4, 1, 3],
            ["MlaPrologV3Opt", "MlaPrologV3Opt", "MIX_AIV", 5, 1, 3],
            *[
                [name, "", "MIX_AIC", i, 999, 3]
                for i, name in enumerate(
                    (
                        "MlaPrologV30",
                        "MlaPrologV3Grad",
                        "MyMlaPrologV3",
                        "MlaPrologV3Opt_bad",
                        "MlaPrologV2",
                        "aclnnMlaPrologV3",
                        "MlaPrologV3OptGetWorkspaceSize",
                    )
                )
            ],
        ]
        self.profile("dp2_pp0_rank0_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv", data)
        self.profile(
            "op_summary.csv",
            [["Op Name", "Task Start Time(us)", "Task Duration(us)"], ["MlaPrologV3", 1, 20]],
        )
        self.run_cli("--require", "opt")
        groups = self.table("summary.csv")
        self.assertEqual(
            [(g["dp"], g["op"], g["count"]) for g in groups],
            [("2", "MlaPrologV3", "1"), ("2", "MlaPrologV3Opt", "2")],
        )
        self.run_cli("--source", "op_summary", "--require", "opt", fails=True)
        self.assertEqual(self.table("samples.csv")[0]["duration_us"], "20")

    def test_trace_device_only_with_late_metadata(self):
        event = {"name": "MlaPrologV3Opt", "ph": "X", "ts": 1, "dur": 7.75, "pid": 10, "tid": 7}
        events = [
            event,
            dict(event, pid=11),
            dict(event, ts=5, cat="mstx"),
            dict(event, ph="i", ts=4),
            dict(event, pid=12, cat="cpu_op", args={"Task Type": "MIX_AIC"}),
            dict(event, pid=13, args={"Task Type": "KERNEL_MIX_AIC", "Device Id": 5}),
            dict(event, pid=10, ts=6, args={"Task Type": "KERNEL_MIX_AIV"}),
            dict(event, pid=13, name="npu::npu_mla_prolog_v3", args={"Task Type": "None"}),
            {"name": "process_name", "pid": 10, "ph": "M", "args": {"name": "Ascend Hardware"}},
            {"name": "process_labels", "pid": 10, "ph": "M", "args": {"labels": "NPU 3"}},
        ]
        with gzip.open(self.root / "trace_view.json.gz", "wt") as f:
            json.dump(events, f)
        (self.root / "torch.pt.trace.json").write_text(json.dumps({"traceEvents": events}))
        self.run_cli("--require", "opt")
        self.assertEqual(
            [(r["stream_id"], r["device"], r["duration_us"]) for r in self.table("samples.csv")],
            [("7", "3", "7.75"), ("7", "5", "7.75")],
        )

    def test_missing_empty_invalid_and_skipped(self):
        self.run_cli(fails=True)
        header = ["Name", "Start Time(us)", "Duration(us)"]
        for duration in ["0", "NaN", "Infinity", "bad"]:
            self.profile("kernel_details.csv", [header, ["MlaPrologV3", 1, duration]])
            self.run_cli(fails=True)
        self.profile("kernel_details.csv", [header, ["MatMulV3", 1, 5]])
        self.run_cli(fails=True)
        self.profile("kernel_details.csv", [header, ["MlaPrologV3", 1, 5]])
        self.run_cli("--skip", "1", fails=True)
        self.assertFalse(self.out.exists())


def fixture(root, mode):
    path = root / mode / "kernel_details.csv"
    path.parent.mkdir(parents=True)
    path.write_text(
        "Name,Type,Start Time(us),Duration(us),Accelerator Core,Device_id\n"
        f"MlaPrologV3{'Opt' if mode == 'opt' else ''},,1,12.75,MIX_AIC,0\n"
    )
    return path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == "/v1/models":
            self.wfile.write(b'{"data":[{"id":"glm","max_model_len":131072}]}')
        else:
            self.wfile.write(b"vllm:num_requests_running 1\nvllm:num_requests_waiting 0\n")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        if self.path == "/tokenize":
            self.wfile.write(b'{"tokens":[10,20,30]}')
            return
        if self.path == "/stop_profile":
            fixture(self.server.root, self.server.mode)
            return
        if self.path == "/start_profile":
            return
        count = body["max_tokens"]
        for i in range(count):
            self.wfile.write(b'data: {"choices":[{"token_ids":[27]}]}\n\n')
            self.wfile.flush()
            if count > 1:
                time.sleep(0.003)
        usage = {
            "prompt_tokens": len(body["prompt"]),
            "completion_tokens": count,
            "prompt_tokens_details": {"cached_tokens": len(body["prompt"]) - 1},
        }
        self.wfile.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\ndata: [DONE]\n\n").encode())


class NetworkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_stale_and_wrong_route(self):
        old = fixture(self.root, "opt")
        with self.assertRaises(ValueError):
            measure.fresh_files(self.root, {old}, 1, 0)
        stock = fixture(self.root, "stock")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(ValueError):
                measure.verify_route([stock], "opt", self.root)
            with self.assertRaises(ValueError):
                measure.verify_route([stock, old], "opt", self.root)
            with self.assertRaises(ValueError):
                measure.verify_route([old], "stock", self.root)

    def test_mixed_routes(self):
        trace = fixture(self.root, "opt")
        with trace.open("a") as f:
            f.write("MlaPrologV3,,2,20,MIX_AIC,0\n")
        warning = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(warning):
            measure.verify_route([trace], "opt", self.root)
            with self.assertRaises(ValueError):
                measure.verify_route([trace], "stock", self.root)
        self.assertIn("回退", warning.getvalue())
        with (self.root / "summary.csv").open() as f:
            self.assertEqual({row["op"] for row in csv.DictReader(f)}, {"MlaPrologV3", "MlaPrologV3Opt"})

    def test_token_differences(self):
        for incompatible in ({"prompt": "wrong"}, {"other": "same"}, {}):
            with self.assertRaises(ValueError):
                measure.compare_tokens({"prompt": "same"}, incompatible)

    def test_benchmark_result_supports_both_directory_layouts(self):
        with self.assertRaises(ValueError):
            measure.benchmark_result(self.root)
        for i in range(2):
            historical = self.root / str(i) / "result.json"
            historical.parent.mkdir()
            historical.touch()
            if not i:
                self.assertEqual(measure.benchmark_result(self.root), historical)
        with self.assertRaises(ValueError):
            measure.benchmark_result(self.root)
        current = self.root / "result.json"
        current.touch()
        self.assertEqual(measure.benchmark_result(self.root), current)

    def test_loopback_pair(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        server.root = self.root
        for mode in ("stock", "opt"):
            server.mode = mode
            out = self.root / f"out-{mode}"
            flags = [
                "measure.py",
                mode,
                "--dp",
                "1",
                "--batch",
                "1",
                "--profile",
                str(self.root),
                "--out",
                str(out),
                "--base-url",
                f"http://127.0.0.1:{server.server_port}",
                "--wait",
                "10",
            ]
            if mode == "opt":
                flags += ["--reference", str(self.root / "out-stock/tokens.json")]
            with patch("sys.argv", flags):
                measure.main()
            self.assertIn("12.75", (out / "summary.csv").read_text())
            self.assertEqual(len(json.loads((out / "tokens.json").read_text())["tokens"]), 2)


if __name__ == "__main__":
    unittest.main()
