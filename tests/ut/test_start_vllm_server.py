# SPDX-License-Identifier: Apache-2.0
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestStartVllmServer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name).resolve()
        self.model = self.directory / "model with spaces"
        self.model.mkdir()
        self.metrics = self.directory / "metrics"
        source = Path(__file__).resolve().parents[2] / "scripts" / "start_vllm_server.sh"
        self.content = source.read_text()
        for name, path in (("model_path", self.model), ("export PROMETHEUS_MULTIPROC_DIR", self.metrics)):
            assignments = [line for line in self.content.splitlines() if line.startswith(f"{name}=")]
            self.assertEqual(len(assignments), 1, name)
            self.content = self.content.replace(assignments[0], f"{name}={shlex.quote(str(path))}", 1)
        self.script = self.directory / "scripts" / source.name
        self.helper = self.script.parent / "mla950/preflight.py"
        self.helper.parent.mkdir(parents=True)
        kvip_env = self.directory / "third_party/KVIP/scripts/env.sh"
        kvip_env.parent.mkdir(parents=True)
        kvip_env.write_text("export KVAF_BATCH_GET_KERNEL=/tmp/build/kernel/batch_get\n")
        self.capture = self.directory / "launch.json"
        self.calls = self.directory / "preflight.log"
        # Keep profile paths fixed for exact argv comparisons, even on hosts without GNU timeout.
        for name, body in (("date", "echo 20260101_000000"), ("timeout", 'shift\nexec "$@"')):
            program = self.directory / name
            program.write_text(f"#!/bin/sh\n{body}\n")
            program.chmod(0o755)
        executable = self.directory / "vllm"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            f"with open({str(self.capture)!r}, 'w') as output:\n"
            "    json.dump({'arguments': sys.argv[1:], 'environment': dict(os.environ)}, output)\n"
            "sys.exit(23)\n"
        )
        executable.chmod(0o755)
        self.proxy_names = ("http_proxy", "https_proxy", "ftp_proxy", "all_proxy")
        self.environment = dict(os.environ, PATH=f"{self.directory}{os.pathsep}{os.environ['PATH']}")
        for name in (
            "BASH_ENV",
            "ASCEND_LAUNCH_BLOCKING",
            "VLLM_ASCEND_ENABLE_GLM53_HYBRID",
            "VLLM_ASCEND_GLM53_ALLOW_MTP",
        ):
            self.environment.pop(name, None)
        for name in self.proxy_names:
            self.environment[name] = self.environment[name.upper()] = "http://proxy.invalid:8080"

    def launch(self, *args, status=0, expect_preflight=False):
        self.script.write_text(self.content)
        self.calls.write_text("")
        self.helper.write_text(
            "import os\n"
            f"with open({str(self.calls)!r}, 'a') as log:\n"
            "    print(os.environ['ASCEND_RT_VISIBLE_DEVICES'], file=log)\n"
            f"raise SystemExit({status})\n"
        )
        result = subprocess.run(
            ["bash", str(self.script), *args],
            cwd=self.directory,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertEqual(self.calls.read_text().splitlines(), ["0,1,2,3,4,5,6,7"] if expect_preflight else [])
        return json.loads(self.capture.read_text())

    def test_launch_arguments_environment_and_exit_status(self):
        launch = self.launch()
        arguments = launch["arguments"]
        self.assertEqual(arguments[:2], ["serve", str(self.model)])
        self.assertEqual(arguments.count(str(self.model)), 1)
        for flag, expected in (
            ("--tensor-parallel-size", "1"),
            ("--data-parallel-size", "8"),
            ("--data-parallel-size-local", "8"),
            ("--port", "8080"),
            ("--max-model-len", "131072"),
            ("--max-num-batched-tokens", "4096"),
        ):
            self.assertEqual(arguments[arguments.index(flag) + 1], expected, flag)
        configs = {
            flag: json.loads(arguments[arguments.index(flag) + 1])
            for flag in ("--compilation-config", "--speculative-config", "--additional-config")
        }
        self.assertEqual(configs["--compilation-config"]["cudagraph_mode"], "FULL_DECODE_ONLY")
        self.assertEqual(configs["--speculative-config"]["num_speculative_tokens"], 3)
        self.assertIs(configs["--speculative-config"]["enforce_eager"], True)
        self.assertIs(configs["--additional-config"]["enable_dsa_cp"], False)
        self.assertIs(configs["--additional-config"]["kvaf_config"]["enabled"], True)
        self.assertNotIn("enable_mla_prolog_v3_opt", configs["--additional-config"])
        exported = launch["environment"]
        self.assertEqual(exported["VLLM_ASCEND_ENABLE_GLM53_HYBRID"], "0")
        self.assertEqual(exported["VLLM_ASCEND_GLM53_ALLOW_MTP"], "0")
        self.assertEqual(exported["ASCEND_LAUNCH_BLOCKING"], "0")
        for name in self.proxy_names:
            self.assertNotIn(name, exported)
            self.assertNotIn(name.upper(), exported)
        self.assertEqual(exported["VLLM_ASCEND_ENABLE_FLASHCOMM1"], "0")
        self.assertEqual(exported["HCCL_CONNECT_TIMEOUT"], "1800")
        self.assertEqual(exported["HCCL_EXEC_TIMEOUT"], "1800")
        self.assertEqual(exported["HCCL_IF_IP"], "141.62.38.12")
        for name in ("GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME"):
            self.assertEqual(exported[name], "enp34s0f1")
        self.assertEqual(exported["ASCEND_RT_VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7")
        plog = Path(exported["ASCEND_PROCESS_LOG_PATH"])
        self.assertEqual(plog.name, "plog")
        self.assertTrue(plog.is_relative_to(self.directory))
        self.assertTrue(plog.is_dir())
        self.assertEqual(exported["PROMETHEUS_MULTIPROC_DIR"], str(self.metrics))
        self.assertTrue(self.metrics.is_dir())

    def test_dsa_cp_skips_preflight_and_preserves_environment_overrides(self):
        self.content = self.content.replace("enable_dsa_cp=false", "enable_dsa_cp=true", 1)
        self.environment["ASCEND_LAUNCH_BLOCKING"] = "1"
        self.environment["VLLM_ASCEND_ENABLE_GLM53_HYBRID"] = "1"
        self.environment["VLLM_ASCEND_GLM53_ALLOW_MTP"] = "1"
        launch = self.launch("--mla-prolog-v3-opt", expect_preflight=False)
        self.assertEqual(launch["environment"]["ASCEND_LAUNCH_BLOCKING"], "1")
        self.assertEqual(launch["environment"]["VLLM_ASCEND_ENABLE_GLM53_HYBRID"], "1")
        self.assertEqual(launch["environment"]["VLLM_ASCEND_GLM53_ALLOW_MTP"], "1")
        arguments = launch["arguments"]
        additional_config = json.loads(arguments[arguments.index("--additional-config") + 1])
        self.assertIs(additional_config["enable_dsa_cp"], True)
        self.assertNotIn("enable_mla_prolog_v3_opt", additional_config)

    def test_rollback_and_failed_preflight_preserve_all_other_arguments(self):
        cache = self.directory / "build/mla950" / ("a" * 64)
        cache.mkdir(parents=True)
        for name in ("libmla950.so", "libmla950_kernel.so"):
            (cache / name).write_bytes(b"cached")
        stock = self.launch()["arguments"]
        idx = stock.index("--additional-config") + 1
        self.assertNotIn("enable_mla_prolog_v3_opt", json.loads(stock[idx]))
        enable = "--mla-prolog-v3-opt"
        optimized = self.launch(enable, expect_preflight=True)["arguments"]
        config = json.loads(optimized[idx])
        self.assertIs(config.pop("enable_mla_prolog_v3_opt"), True)
        self.assertEqual(optimized[:idx] + [json.dumps(config)] + optimized[idx + 1 :], stock)
        self.assertEqual(self.launch()["arguments"], stock)
        for status in (3, 7, 124):  # Unsupported device, validation failure, timeout.
            with self.subTest(status=status):
                self.assertEqual(self.launch(enable, status=status, expect_preflight=True)["arguments"], stock)
        self.content = self.content.replace("enable_mla_prolog_v3_opt=false", "enable_mla_prolog_v3_opt=true", 1)
        self.assertEqual(self.launch(expect_preflight=True)["arguments"], optimized)
        self.assertEqual(self.launch("--no-mla-prolog-v3-opt")["arguments"], stock)
        for name in ("libmla950.so", "libmla950_kernel.so"):
            self.assertEqual((cache / name).read_bytes(), b"cached")

    def test_custom_kvip_root_with_and_without_rollback(self):
        root = self.directory / "KVIP checkout"
        (root / "scripts").mkdir(parents=True)
        (root / "scripts/env.sh").write_text("export KVAF_BATCH_GET_KERNEL=/tmp/custom/kernel/batch_get\n")
        kvip = ("--kvip-root", str(root))
        enable = "--mla-prolog-v3-opt"
        disable = "--no-mla-prolog-v3-opt"
        for flags in (kvip, (*kvip, enable), (enable, *kvip), (*kvip, disable), (disable, *kvip)):
            with self.subTest(flags=flags):
                args = self.launch(*flags, expect_preflight=enable in flags)["arguments"]
                config = json.loads(args[args.index("--additional-config") + 1])
                self.assertEqual(config["kvaf_config"]["build_dir"], "/tmp/custom")
                self.assertEqual("enable_mla_prolog_v3_opt" in config, enable in flags)


if __name__ == "__main__":
    unittest.main()
