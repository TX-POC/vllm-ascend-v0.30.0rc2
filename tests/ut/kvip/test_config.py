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
                    "32",
                    "8",
                    "false",
                    "auto",
                    "aiv, gather_read",
                    "32768",
                    "5",
                    "true",
                ],
                input=body,
                text=True,
                capture_output=True,
                check=True,
            )
            config = json.loads(result.stdout)
            self.assertIs(config["enable_mla_prolog_v3_opt"], True)
            self.assertEqual(config["kvaf_config"]["decode_backend"], backend)
            self.assertEqual(config["kvaf_config"]["autotune_backends"], ["aiv", "gather_read"])
            self.assertEqual(config["kvaf_config"]["hot_tokens"], 16384)
            ratio = config["kvaf_config"]["logical_history_to_target_ratio"]
            self.assertEqual(ratio, 5)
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
            "32",
            "8",
        ]
        for value in ("true", "false", "1"):
            result = subprocess.run(
                [sys.executable, "-", *base, value, "auto", "", "0", "0", "false"],
                input=body,
                text=True,
                capture_output=True,
            )
            if value == "1":
                self.assertNotEqual(result.returncode, 0)
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                config = json.loads(result.stdout)
                self.assertNotIn("enable_mla_prolog_v3_opt", config)
                self.assertIs(config["kvaf_config"]["decode_prefetch_next_layer"], value == "true")
        base[1] = "false"
        result = subprocess.run(
            [sys.executable, "-", *base, "false", "auto", "", "0", "0", "false"],
            input=body,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertNotIn("kvaf_config", json.loads(result.stdout))


class CrossLayerPrefetchTest(unittest.TestCase):
    def test_cross_layer_prefetch_and_removed_options(self):
        import importlib.util

        path = Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/kvaf/config.py"
        spec = importlib.util.spec_from_file_location("prefetch_config", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            config = module.KVAFConfig.from_dict({"decode_prefetch_next_layer": True})
            self.assertEqual(
                (config.physical_group_size, config.hbm_group_size, config.decode_index_share_group_size),
                (1, 4, 4),
            )
            self.assertTrue(config.dual_runtime and config.decode_prefetch_second_layer)
            for conflict in ({"physical_group_size": 4}, {"dual_runtime": False}):
                with self.assertRaises(ValueError):
                    module.KVAFConfig.from_dict({"decode_prefetch_next_layer": True, **conflict})
            enabled = {"enabled": True, "build_dir": "/tmp/build-npu"}
            defaults = module.KVAFConfig.from_dict(enabled)
            self.assertEqual((defaults.logical_history_to_target_ratio, defaults.resident_threshold), (5, 32768))
            disabled = module.KVAFConfig.from_dict({**enabled, "resident_threshold": 0})
            self.assertEqual((disabled.logical_history_to_target_ratio, disabled.resident_threshold), (0, 0))
            fused = module.KVAFConfig.from_dict(
                {**enabled, "decode_backend": "li_fetch", "decode_prefetch_next_layer": True}
            )
            self.assertEqual((fused.logical_history_to_target_ratio, fused.resident_threshold), (5, 32768))
            self.assertTrue(fused.dual_runtime and fused.decode_prefetch_second_layer)
            self.assertEqual((fused.physical_group_size, fused.hbm_group_size), (1, 4))
            self.assertFalse(fused.enable_miss_stats)
            settings = {**enabled, "decode_backend": "li_fetch", "hbm_group_size": 4}
            consumer = module.KVAFConfig.from_dict({**settings, "enable_miss_stats": True}, pd=True)
            self.assertTrue(consumer.enable_miss_stats)
            for value in (1, "true", None):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "enable_miss_stats"):
                    module.KVAFConfig.from_dict({**settings, "enable_miss_stats": value}, pd=True)
            for name in ("transport", "intermediate_fetches", "prefetch_tokens"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                    module.KVAFConfig.from_dict({name: None})
        finally:
            sys.modules.pop(spec.name, None)
