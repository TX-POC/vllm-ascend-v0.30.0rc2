# SPDX-License-Identifier: Apache-2.0
"""Exercise the real build cache with a simulated compiler and validator."""

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestMla950Preflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "test checkout"
        shutil.copytree(ROOT / "csrc/mla950", self.root / "csrc/mla950")
        for name in ("scripts/mla950/build.sh", "scripts/mla950/preflight.py", "vllm_ascend/ops/mla_prolog_v3_opt.py"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, self.root / name)
        runtime = SimpleNamespace(
            __version__="test",
            version=SimpleNamespace(cann="test"),
            _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True),
            inference_mode=lambda: lambda fn: fn,
        )
        with patch.dict(
            sys.modules, {"torch": runtime, "torch_npu": runtime, "vllm.logger": SimpleNamespace(logger=Mock())}
        ):
            adapter = load(self.root / "vllm_ascend/ops/mla_prolog_v3_opt.py")
            sys.modules["vllm_ascend.ops.mla_prolog_v3_opt"] = adapter
            self.helper = load(self.root / "scripts/mla950/preflight.py")
        self.props = SimpleNamespace(name="Ascend950DT_9582", cube_core_num=32, vector_core_num=64)
        self.helper.torch = SimpleNamespace(npu=SimpleNamespace(get_device_properties=Mock(return_value=self.props)))
        self.run = Mock(side_effect=self.simulate)
        self.helper.subprocess = SimpleNamespace(run=self.run)
        self.lib = self.helper.library_path(self.root)

    def simulate(self, cmd, cwd, check):
        self.assertEqual(cwd, self.root)
        self.assertTrue(check)
        self.assertFalse(self.lib.is_file(), "a candidate was published before validation")
        if cmd[0] == "bash":
            self.assertEqual(cmd[1], "scripts/mla950/build.sh")
            self.assertEqual(cmd[3], sys.executable)
            stage = cwd / cmd[2]
            (stage / self.lib.name).touch()
            (stage / "libmla950_kernel.so").touch()
        else:
            self.assertEqual(cmd[:-1], [sys.executable, "scripts/mla950/preflight.py", "--lib"])
            self.assertTrue(Path(cmd[-1]).is_file())

    def test_cold_start_warm_start_and_changed_sources(self):
        self.assertTrue(self.helper.prepare(self.root))
        self.assertTrue(self.lib.is_file())
        self.assertTrue(self.helper.prepare(self.root))
        self.assertEqual(self.run.call_count, 2)
        previous = self.lib
        header = next((self.root / "csrc/mla950/vendor").rglob("*.h"))
        header.write_bytes(header.read_bytes() + b"\n")
        self.helper.library_path.cache_clear()  # New process after an update.
        self.lib = self.helper.library_path(self.root)
        self.assertNotEqual(previous, self.lib)
        self.assertTrue(self.helper.prepare(self.root))
        self.assertTrue(self.lib.is_file())
        self.assertEqual(self.run.call_count, 4)

    def test_unsupported_device_skips_even_a_warm_cache(self):
        self.assertTrue(self.helper.prepare(self.root))
        self.props.cube_core_num = 28
        self.run.reset_mock()
        self.assertFalse(self.helper.prepare(self.root))
        self.run.assert_not_called()

    def test_compile_or_validation_failure_never_publishes(self):
        for failed_step in ("bash", sys.executable):

            def fail(cmd, failed_step=failed_step, **kwargs):
                self.simulate(cmd, **kwargs)
                if cmd[0] == failed_step:
                    raise subprocess.CalledProcessError(1, cmd)

            self.run.side_effect = fail
            with self.assertRaises(subprocess.CalledProcessError):
                self.helper.prepare(self.root)
            self.assertFalse(self.lib.parent.exists())

    def test_incomplete_cache_is_rebuilt(self):
        self.lib.parent.mkdir(parents=True)
        self.lib.with_name("libmla950_kernel.so").touch()
        self.assertTrue(self.helper.prepare(self.root))
        self.assertTrue(self.lib.is_file())
        self.assertEqual(self.run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
