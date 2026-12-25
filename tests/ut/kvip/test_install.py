# SPDX-License-Identifier: Apache-2.0
"""Check pinned KVIP and KVAF installation without NPU or network access."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KVIP_REVISION = "98e485a209d8329bdd626ac6b15143a782483f73"
KVAF_REVISION = "ae2c773ffbcff2e98d9113a92b2696157c237286"


class ExternalKvipInstallTest(unittest.TestCase):
    def test_pd_install_and_launch_use_the_same_pinned_kvip(self):
        scripts = ROOT / "scripts"
        pins = subprocess.check_output(
            [
                "bash",
                "-c",
                "source scripts/kvaf_dependency_versions.sh && "
                'echo "$kvip_revision" "$kvip_release_revision" "$kvaf_revision" "$kvaf_release_revision"',
            ],
            cwd=ROOT,
            text=True,
        ).split()
        pd_kvip, release_kvip, pd_sdk, release_sdk = pins
        self.assertEqual(pd_kvip, KVIP_REVISION)
        self.assertEqual(release_kvip, KVIP_REVISION)
        self.assertEqual(release_sdk, KVAF_REVISION)
        self.assertNotEqual(pd_sdk, release_sdk)
        build = (scripts / "build_kvaf_pd.sh").read_text()
        self.assertIn(f"kvip_rev={pd_kvip}\n", build)
        self.assertIn(f"sdk_rev={pd_sdk}\n", build)
        version = build.split("\nfw_rev=", 1)[1][:9]
        for role in ("p", "d"):
            launcher = (scripts / f"{role}_start.sh").read_text()
            self.assertIn(f"/kvaf-pd-{version}/env-{role}.sh", launcher)

    def run_install(self, dirty=False, source_only=False, old_kvaf=False, pinned=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "scripts").mkdir()
            script = (ROOT / "scripts/install_kvip.sh").read_text(encoding="utf-8")
            (root / "scripts/install_kvip.sh").write_bytes(script.encode())
            shutil.copy(ROOT / "scripts/kvaf_dependency_versions.sh", root / "scripts")
            checkout = root / "third_party/KVIP"
            (checkout / "scripts").mkdir(parents=True)
            (checkout / ".git").mkdir()
            (checkout / "scripts/build.sh").write_text('printf "BUILD %s\\n" "$@"\n')
            if dirty:
                (checkout / "local.py").write_text("local edits")
            if pinned:
                (root / "third_party/KVAF/.git").mkdir(parents=True)
            if old_kvaf:
                (root / "third_party/KVAF").mkdir()
                (root / "third_party/KVAF/local.txt").write_text("preserve")
            binaries = root / "bin"
            binaries.mkdir()
            git = binaries / "git"
            template = root / "build-template.sh"
            template.write_text('printf "BUILD %s\\n" "$@"\n')
            git.write_text(
                '#!/bin/bash\ncase "$*" in\n'
                '  clone*) target="${@: -1}"; mkdir -p "$target/scripts"; '
                'cp "$BUILD_TEMPLATE" "$target/scripts/build.sh"; echo "CLONE $*" ;;\n'
                '  *"KVIP rev-parse HEAD") echo "$TEST_KVIP_REVISION" ;;\n'
                '  *"KVAF rev-parse HEAD") echo "$TEST_KVAF_REVISION" ;;\n'
                '  *"checkout --detach"*) echo "CHECKOUT $*" ;;\n'
                '  *) echo "Unexpected git command: $*" >&2; exit 1 ;;\n'
                "esac\n"
            )
            git.chmod(0o755)
            python = binaries / "python3"
            python.write_text('#!/bin/bash\necho "URMA_BUILD $*"\n')
            python.chmod(0o755)
            headers = root / "include/boost/property_tree"
            headers.mkdir(parents=True)
            (headers / "json_parser.hpp").touch()
            env = dict(
                os.environ,
                PATH=f"{binaries}:{os.environ['PATH']}",
                BOOST_INCLUDEDIR=str(root / "include"),
                BUILD_TEMPLATE=str(template),
                TEST_KVIP_REVISION=KVIP_REVISION if pinned else "old",
                TEST_KVAF_REVISION=KVAF_REVISION if pinned else "old",
            )
            args = ["bash", str(root / "scripts/install_kvip.sh")]
            args += ["--source-only"] if source_only else ["--skip-kvaf-build"]
            result = subprocess.run(args, env=env, capture_output=True, text=True)
            backups = list((root / "third_party").glob("KVIP-backup.*/KVIP/local.py"))
            self.assertEqual(len(backups), int(dirty))
            if dirty:
                self.assertEqual(backups[0].read_text(), "local edits")
            if old_kvaf:
                backups = list((root / "third_party").glob("KVAF-backup.*/KVAF/local.txt"))
                self.assertEqual(len(backups), 1)
                self.assertEqual(backups[0].read_text(), "preserve")
            return result

    def test_build_uses_external_checkout_and_explicit_kvaf_root(self):
        result = self.run_install()
        self.assertEqual(result.returncode, 0, result.stderr)
        clone = "clone --no-checkout --branch"
        self.assertIn(f"{clone} main https://gitcode.com/CacheOS/KVIP.git", result.stdout)
        self.assertIn(f"{clone} main https://gitcode.com/CacheOS/KVAF.git", result.stdout)
        self.assertIn(f"checkout --detach {KVIP_REVISION}", result.stdout)
        self.assertIn(f"checkout --detach {KVAF_REVISION}", result.stdout)
        self.assertIn("BUILD --kvaf-root", result.stdout)
        self.assertIn("BUILD --with-aicpu", result.stdout)
        self.assertIn("/third_party/KVAF", result.stdout)
        self.assertNotIn("BUILD --skip-kvaf-build", result.stdout)
        self.assertIn("BUILD urma", result.stdout)
        self.assertNotIn("URMA_BUILD", result.stdout)

    def test_upgrade_preserves_checkout_and_forces_rebuild(self):
        result = self.run_install(old_kvaf=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Previous KVAF preserved", result.stdout)
        self.assertNotIn("BUILD --skip-kvaf-build", result.stdout)

    def test_pinned_checkouts_need_no_source_changes(self):
        result = self.run_install(pinned=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("source ready:"), 2)
        self.assertNotIn("CLONE", result.stdout)
        self.assertIn("BUILD --skip-kvaf-build", result.stdout)

    def test_source_only_prepares_without_compilation(self):
        result = self.run_install(source_only=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("BUILD --prepare-only", result.stdout)
        self.assertIn("BUILD urma", result.stdout)
        self.assertNotIn("URMA_BUILD", result.stdout)

    def test_dirty_checkout_is_preserved_and_built(self):
        result = self.run_install(dirty=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Previous KVIP preserved", result.stdout)
        self.assertIn("BUILD", result.stdout)


class DualRuntimeAliasTest(unittest.TestCase):
    def test_legacy_alias_uses_unified_install(self):
        with tempfile.TemporaryDirectory() as directory:
            scripts = Path(directory) / "scripts"
            scripts.mkdir()
            (scripts / "install_kvaf.sh").write_bytes((ROOT / "scripts/install_kvaf.sh").read_bytes())
            (scripts / "install_kvip.sh").write_text("echo unified-kvip\n")
            result = subprocess.run(
                ["bash", str(scripts / "install_kvaf.sh"), "--dual-runtime"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(result.stdout.strip(), "unified-kvip")
