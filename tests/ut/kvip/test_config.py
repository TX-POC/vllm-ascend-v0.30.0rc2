# SPDX-License-Identifier: Apache-2.0
"""Validate the actual launch script's backend configuration serialization."""

import json
import subprocess
import sys
import unittest
from pathlib import Path


class LaunchConfigTest(unittest.TestCase):
    def test_backend_switch_reaches_additional_config(self):
        script = (Path(__file__).resolve().parents[3] / "scripts/start_vllm_server.sh").read_text()
        body = script.split('additional_config="$(python3 - ', 1)[1].split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        for backend in ("batch_get", "li_fetch"):
            result = subprocess.run(
                [
                    sys.executable,
                    "-",
                    "false",
                    "true",
                    "127.0.0.1:28999",
                    "/tmp/build",
                    "16",
                    "{}",
                    "false",
                    "16384",
                    backend,
                    "8",
                    "32",
                    "8",
                    "512",
                    "ubmem",
                    "4",
                    "null",
                    "1",
                    "false",
                    "false",
                ],
                input=body,
                text=True,
                capture_output=True,
                check=True,
            )
            config = json.loads(result.stdout)
            self.assertEqual(config["kvaf_config"]["decode_backend"], backend)
            self.assertEqual(config["kvaf_config"]["transport"], "ubmem")
            self.assertEqual(config["kvaf_config"]["intermediate_fetches"], 8)
            self.assertEqual(config["kvaf_config"]["hot_tokens"], 16384)
            self.assertEqual(config["kvaf_config"]["prefetch_tokens"], 512)
            self.assertTrue(config["enable_cpu_binding"])
            self.assertEqual(config["kvaf_config"]["put_interval_steps"], 32)
            self.assertEqual(config["kvaf_config"]["put_overlap_steps"], 8)

    def test_decode_settings_reach_service_and_reject_invalid_values(self):
        script = (Path(__file__).resolve().parents[3] / "scripts/start_vllm_server.sh").read_text()
        body = script.split('additional_config="$(python3 - ', 1)[1].split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        base = [
            "false",
            "true",
            "127.0.0.1:28999",
            "/tmp/build",
            "16",
            "{}",
            "false",
            "16384",
            "batch_get",
            "8",
            "32",
            "8",
            "512",
            "urma",
        ]
        cases = (
            (["4", "null", "1", "false", "false"], (4, None, 1, False, False)),
            (["1", "4", "4", "true", "true"], (1, 4, 4, True, True)),
            (["1", "1", "4", "false", "true"], (1, 1, 4, False, True)),
        )
        keys = (
            "physical_group_size",
            "hbm_group_size",
            "decode_index_share_group_size",
            "decode_prefetch_second_layer",
            "dual_runtime",
        )
        for values, expected in cases:
            result = subprocess.run(
                [sys.executable, "-", *base, *values], input=body, text=True, capture_output=True, check=True
            )
            config = json.loads(result.stdout)["kvaf_config"]
            self.assertEqual(tuple(config[key] for key in keys), expected)
            self.assertIs(type(config[keys[3]]), bool)
            self.assertIs(type(config[keys[4]]), bool)
        for values in (
            ("2", "4", "4", "true", "true"),
            ("1", "0", "4", "true", "true"),
            ("1", "4", "4", "1", "true"),
            ("1", "4", "4", "false", "1"),
        ):
            result = subprocess.run([sys.executable, "-", *base, *values], input=body, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
        base[1] = "false"
        result = subprocess.run(
            [sys.executable, "-", *base, *cases[0][0]], input=body, text=True, capture_output=True, check=True
        )
        self.assertNotIn("kvaf_config", json.loads(result.stdout))


class PrefetchBudgetTest(unittest.TestCase):
    def test_equal_window_budget_and_validation(self):
        import importlib.util

        path = Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/kvaf/config.py"
        spec = importlib.util.spec_from_file_location("prefetch_config", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            defaults = module.KVAFConfig(decode_backend="li_fetch")
            self.assertEqual((defaults.intermediate_fetches, defaults.prefetch_tokens), (4, 1024))
            for total in (0, 512, 1024, 2048):
                config = module.KVAFConfig(decode_backend="li_fetch", prefetch_tokens=total, intermediate_fetches=8)
                self.assertEqual(config.prefetch_tokens // config.intermediate_fetches, total // 8)
            for total, windows in ((513, 8), (512, 1), (2048, 4), (4096, 8), (-1, 8), (True, 8)):
                with self.assertRaises(ValueError):
                    module.KVAFConfig(decode_backend="li_fetch", prefetch_tokens=total, intermediate_fetches=windows)
        finally:
            sys.modules.pop(spec.name, None)
