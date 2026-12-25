# SPDX-License-Identifier: Apache-2.0
"""Manual deployment scripts forward native arguments to the chosen Python."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestDirectPDStart(unittest.TestCase):
    def test_pooled_entries_are_standalone_and_preserve_global_topology(self):
        root = Path(__file__).resolve().parents[2]
        routes = []
        for role, node in (("p", 0), ("p", 1), ("d", 0), ("d", 1)):
            with self.subTest(role=role, node=node), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp)
                environment = target / "third_party/KVIP/scripts/env.sh"
                environment.parent.mkdir(parents=True)
                environment.write_text("# CPU-only command capture\n")
                interpreter = target / "python"
                interpreter.write_text(
                    f"#!{sys.executable}\nimport json,sys,os\n"
                    "print(json.dumps({'args':sys.argv[1:],'ip':os.environ['VLLM_HOST_IP'],"
                    "'devices':os.environ['ASCEND_RT_VISIBLE_DEVICES']}))\n"
                )
                interpreter.chmod(0o755)
                source = (root / f"examples/disaggregated_prefill_v1/kvaf_pooled/{role}{node}_start.sh").read_text()
                script = target / "standalone.sh"
                script.write_text(
                    source.replace("/usr/local/python3.12.13/bin/python3", str(interpreter))
                    .replace("/home/c00612283/vllm-ascend-v0.30.0rc2", str(target))
                    .replace("/home/d00843668/profiling_no_pooling", str(target / "profiler"))
                    .replace("/dev/shm/vllm_metrics_", str(target / "metrics_"))
                )
                result = subprocess.run(["bash", str(script)], text=True, capture_output=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = json.loads(result.stdout.splitlines()[-1])
                args = data["args"]

                def value(flag, args=args):
                    self.assertEqual(args.count(flag), 1)
                    return args[args.index(flag) + 1]

                producer = role == "p"
                self.assertEqual(data["ip"], f"141.62.38.{(12 if producer else 24) + node}")
                self.assertEqual(data["devices"], "0,1,2,3,4,5,6,7")
                self.assertEqual(value("--tensor-parallel-size"), "8" if producer else "1")
                self.assertEqual(value("--data-parallel-size"), "2" if producer else "16")
                self.assertEqual(value("--data-parallel-size-local"), "1" if producer else "8")
                self.assertEqual(value("--data-parallel-start-rank"), str(node * (1 if producer else 8)))
                self.assertEqual(value("--data-parallel-address"), f"141.62.38.{12 if producer else 24}")
                self.assertEqual("--headless" in args, node == 1)
                self.assertIn("--enable-expert-parallel", args)
                self.assertIn("--no-enable-prefix-caching", args)
                self.assertEqual(value("--block-size"), "128")
                self.assertEqual(value("--kv-cache-dtype"), "fp8")
                self.assertEqual(value("--attention_config.indexer_kv_dtype"), "fp8")
                self.assertEqual(value("--max-model-len"), "131072")
                self.assertEqual(
                    json.loads(value("--speculative-config"))["num_speculative_tokens"], 1 if producer else 3
                )
                transfer = json.loads(value("--kv-transfer-config"))
                extra = transfer["kv_connector_extra_config"]
                self.assertFalse(extra["source_tp0_only"])
                self.assertEqual(extra["diagnostics_requests"], 1)
                self.assertTrue(extra["verify_kv"])
                additional = json.loads(value("--additional-config"))
                self.assertFalse(additional["enable_dsa_cp"])
                self.assertFalse(additional["c8_enable_reshape_optim"])
                self.assertEqual(additional["kvaf_config"]["enabled"], not producer)
                if producer:
                    self.assertIn("--enforce-eager", args)
                    self.assertEqual(
                        extra["decode_endpoints"],
                        [f"141.62.38.{24 + host}:{31000 + host * 8 + rank}" for host in range(2) for rank in range(8)],
                    )
                    self.assertNotIn("control_backlog", extra)
                else:
                    self.assertNotIn("--enforce-eager", args)
                    self.assertIn("--async-scheduling", args)
                    self.assertEqual(json.loads(value("--compilation-config"))["cudagraph_mode"], "FULL_DECODE_ONLY")
                    self.assertEqual(extra["control_backlog"], 128)
                    self.assertEqual(extra["initialization_coordinator"], "141.62.38.26:28998")
                    self.assertTrue(additional["enable_mlapo"])
                    self.assertEqual(additional["finegrained_tp_config"]["lmhead_tensor_parallel_size"], 8)
                    mapping = additional["kvaf_config"]["cpu_addresses"]
                    self.assertEqual(
                        mapping,
                        {str(i): f"141.62.38.{26 + node * 4 + i // 2}:{28997 + (i % 2) * 2}" for i in range(8)},
                    )
                    routes.extend(mapping.values())
                rejected = subprocess.run(["bash", str(script), "--dry-run"], capture_output=True, check=False)
                self.assertEqual(rejected.returncode, 2)
        self.assertEqual(len(set(routes)), 16)

    def _launch(self, script, target, env, *args):
        result = subprocess.run(
            ["bash", str(script), *args], cwd=target, env=env, text=True, capture_output=True, timeout=10
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.splitlines()[-1])

    def _check_decode_optimizations(self, script, target, env, baseline):
        self.assertEqual(baseline["oproj"], ["0", "30"])
        args = baseline["args"]
        idx = args.index("--additional-config") + 1
        stock = json.loads(args[idx])
        self.assertFalse(stock["enable_mla_prolog_v3_opt"])
        self.assertTrue(stock["enable_mlapo"])
        env = dict(env, VLLM_ASCEND_ENABLE_OPROJ_PREFETCH="1", VLLM_ASCEND_OPROJ_PREFETCH_MIB="24")
        enable = "--mla-prolog-v3-opt"
        marker = target / "preflight.log"
        self.assertFalse(marker.exists())
        content = script.read_text()
        for status in (0, 3, 7, 124):
            with self.subTest(preflight=status):
                marker.write_text("")
                launch = self._launch(script, target, dict(env, PREFLIGHT_STATUS=str(status)), enable)
                self.assertEqual(marker.read_text().splitlines(), [str(script.parent / "mla950/preflight.py")])
                self.assertEqual(launch["oproj"], ["1", "24"])
                self.assertEqual(launch["args"][:idx], args[:idx])
                config = json.loads(launch["args"][idx])
                self.assertEqual(config, dict(stock, enable_mla_prolog_v3_opt=status == 0))

        for setting, bypass in (
            ("tensor_parallel_size=2", enable),
            ("enable_dsa_cp=true", enable),
            ("enable_mla_prolog_v3_opt=true", "--no-mla-prolog-v3-opt"),
        ):
            with self.subTest(setting=setting):
                marker.write_text("")
                key = setting.split("=")[0]
                lines = (setting if line.startswith(key + "=") else line for line in content.splitlines())
                script.write_text("\n".join(lines))
                launch = self._launch(script, target, env, bypass)
                self.assertFalse(marker.read_text())
                self.assertFalse(json.loads(launch["args"][idx])["enable_mla_prolog_v3_opt"])

    def test_both_manual_entries_preserve_native_config(self):
        scripts = Path(__file__).resolve().parents[2] / "scripts"
        for role in ("p", "d"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as tmp:
                source = scripts / f"{role}_start.sh"
                rejected = subprocess.run(
                    ["bash", str(source), "--dry-run"], text=True, capture_output=True, check=False
                )
                self.assertEqual(rejected.returncode, 2)
                target = Path(tmp)
                model = target / "model"
                model.mkdir()
                sdk = target / "sdk"
                (sdk / "python/kvaf").mkdir(parents=True)
                kvip = target / "KVIP"
                (kvip / "scripts").mkdir(parents=True)
                (kvip / "scripts/env.sh").write_text("# Device environment substituted in CPU UT\n")
                mock_python = target / "python"
                mock_python.write_text(
                    f"#!{sys.executable}\nimport json,sys,os\n"
                    "if sys.argv[1] == '-c': os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
                    "if sys.argv[1].endswith('/preflight.py'):\n"
                    f"    with open({str(target / 'preflight.log')!r}, 'a') as log: print(sys.argv[1], file=log)\n"
                    "    sys.exit(int(os.environ.get('PREFLIGHT_STATUS', '0')))\n"
                    "print(json.dumps({'args':sys.argv[1:],'devices':os.environ['ASCEND_RT_VISIBLE_DEVICES'],"
                    "'oproj':[os.getenv('VLLM_ASCEND_ENABLE_OPROJ_PREFETCH'),"
                    "os.getenv('VLLM_ASCEND_OPROJ_PREFETCH_MIB')],"
                    "'ip':os.environ['HCCL_IF_IP'],'nic':os.environ['HCCL_SOCKET_IFNAME']}))\n"
                )
                mock_python.chmod(0o755)
                build = target / "kvaf-pd-6fdc05b01"
                build.mkdir()
                (build / f"env-{role}.sh").write_text(
                    f'export KVAF_PD_PYTHON="{mock_python}"\n'
                    f'export KVAF_PD_BUILD_DIR="{sdk}"\n'
                    f'export KVAF_PD_KVIP_ROOT="{kvip}"\n'
                )
                script = target / "vllm-ascend-v0.30.0rc2" / "scripts" / source.name
                script.parent.mkdir(parents=True)
                text = source.read_text().replace("/home/c00612283/kvaf_vllm_ascend", str(target))
                text = text.replace(
                    'export PROMETHEUS_MULTIPROC_DIR="/dev/shm/', f'export PROMETHEUS_MULTIPROC_DIR="{target}/'
                )
                script.write_text(text)
                env = dict(os.environ, KVAF_PD_MODEL=str(model))
                env.pop("VLLM_ASCEND_ENABLE_OPROJ_PREFETCH", None)
                env.pop("VLLM_ASCEND_OPROJ_PREFETCH_MIB", None)
                data = self._launch(script, target, env)
                args = data["args"]
                self.assertEqual(args[:3], ["-m", "vllm.entrypoints.cli.main", "serve"])
                self.assertEqual(data["devices"], "0,1,2,3,4,5,6,7")
                self.assertEqual(data["ip"], "141.62.38.12" if role == "p" else "141.62.38.24")
                self.assertEqual(data["nic"], "enp34s0f1")
                self.assertEqual(args[args.index("--tensor-parallel-size") + 1], "1")
                self.assertEqual(args[args.index("--data-parallel-size") + 1], "8")
                self.assertEqual(args[args.index("--data-parallel-size-local") + 1], "8")
                self.assertEqual(args[args.index("--api-server-count") + 1], "1")
                self.assertIn("--enable-prefix-caching" if role == "p" else "--no-enable-prefix-caching", args)
                self.assertEqual(args[args.index("--block-size") + 1], "128")
                profiler = json.loads(args[args.index("--profiler-config") + 1])
                self.assertEqual(
                    profiler["torch_profiler_dir"],
                    "./vllm_profile" if role == "p" else "/home/c00612283/d_decode_profile",
                )
                self.assertEqual(
                    json.loads(args[args.index("--compilation-config") + 1])["cudagraph_mode"], "FULL_DECODE_ONLY"
                )
                additional = json.loads(args[args.index("--additional-config") + 1])
                self.assertFalse(additional["c8_enable_reshape_optim"])
                self.assertEqual(additional["kvaf_config"]["build_dir"], str(sdk))
                transfer = json.loads(args[args.index("--kv-transfer-config") + 1])
                self.assertEqual(transfer["kv_connector_module_path"], "kvaf_pd_transfer_stats_connector")
                extra = transfer["kv_connector_extra_config"]
                self.assertTrue(extra["request_level_transfer"])
                self.assertEqual(extra["cpu_pull_batch_layers"], 1)
                self.assertFalse(extra.get("source_tp0_only", False))
                self.assertEqual(extra.get("diagnostics_requests", 0), 0)
                self.assertEqual(transfer["kv_role"], "kv_producer" if role == "p" else "kv_consumer")
                self.assertEqual(
                    json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"],
                    1 if role == "p" else 3,
                )
                if role == "p":
                    self.assertNotIn("hbm_group_size", additional["kvaf_config"])
                    self.assertEqual(extra["decode_endpoints"], [f"141.62.38.24:{31000 + i}" for i in range(8)])
                    self.assertTrue(extra["push_after_prefill"])
                    self.assertTrue(extra["push_contiguous_slab"])
                else:
                    self.assertTrue(extra["optimize_cpu_pull_pipeline"])
                    self.assertTrue(extra["optimize_first_token_replay"])
                    kvaf = additional["kvaf_config"]
                    self.assertEqual(kvaf["hbm_group_size"], 4)
                    self.assertEqual(kvaf["decode_backend"], "li_fetch")
                    self.assertEqual(kvaf["resident_threshold"], 32768)
                    self.assertEqual(kvaf["logical_history_to_target_ratio"], 5)
                    self.assertEqual(len(set(kvaf["cpu_addresses"].values())), 8)
                    self._check_decode_optimizations(script, target, env, data)


if __name__ == "__main__":
    unittest.main()
