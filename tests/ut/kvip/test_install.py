# SPDX-License-Identifier: Apache-2.0
"""KVIP and official dual-runtime installer checks without NPU or network access."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class ExternalKvipInstallTest(unittest.TestCase):
    def run_install(self, dirty=False, source_only=False, old_kvaf=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "scripts").mkdir()
            script = (ROOT / "scripts/install_kvip.sh").read_text(encoding="utf-8")
            (root / "scripts/install_kvip.sh").write_bytes(script.encode())
            checkout = root / "third_party/KVIP"
            (checkout / "scripts").mkdir(parents=True)
            (checkout / ".git").mkdir()
            (checkout / "scripts/build.sh").write_text('printf "BUILD %s\\n" "$@"\n')
            if dirty:
                (checkout / "local.py").write_text("local edits")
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
                '  *"rev-parse HEAD"*) echo "$TEST_KVAF_REVISION" ;;\n'
                '  *"checkout --detach"*) echo "CHECKOUT $*" ;;\n'
                "esac\n"
            )
            git.chmod(0o755)
            python = binaries / "python3"
            python.write_text('#!/bin/bash\necho "URMA_BUILD $*"\n')
            python.chmod(0o755)
            env = dict(
                os.environ,
                PATH=f"{binaries}:{os.environ['PATH']}",
                BUILD_TEMPLATE=str(template),
                TEST_KVAF_REVISION="old",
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
        self.assertIn("clone --no-checkout --branch main https://gitcode.com/CacheOS/KVIP.git", result.stdout)
        self.assertIn("clone --no-checkout --branch main https://gitcode.com/CacheOS/KVAF.git", result.stdout)
        self.assertIn("checkout --detach d6cfd392f722dd3f96ef6e05175f503aac511dbb", result.stdout)
        self.assertIn("checkout --detach 813f1750a50b7e6c92d5f5397f2fbc05befef6da", result.stdout)
        self.assertIn("BUILD --kvaf-root", result.stdout)
        self.assertIn("/third_party/KVAF", result.stdout)
        self.assertNotIn("BUILD --skip-kvaf-build", result.stdout)
        self.assertIn("BUILD ubmem", result.stdout)
        self.assertIn("URMA_BUILD", result.stdout)

    def test_upgrade_preserves_checkout_and_forces_rebuild(self):
        result = self.run_install(old_kvaf=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Previous KVAF preserved", result.stdout)
        self.assertNotIn("BUILD --skip-kvaf-build", result.stdout)

    def test_source_only_prepares_without_compilation(self):
        result = self.run_install(source_only=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("BUILD --prepare-only", result.stdout)
        self.assertNotIn("URMA_BUILD", result.stdout)

    def test_dirty_checkout_is_preserved_and_built(self):
        result = self.run_install(dirty=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Previous KVIP preserved", result.stdout)
        self.assertIn("BUILD", result.stdout)


def find_bash():
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if git:
        paths = (Path(git).parent / "bash.exe", Path(git).parent.parent / "bin/bash.exe")
        return next((str(path) for path in paths if path.is_file()), None)
    return None


BASH = find_bash()


@unittest.skipUnless(BASH, "Bash is required")
class TestOfficialDualRuntimeInstall(unittest.TestCase):
    def install(
        self,
        existing=None,
        modified=False,
        current=True,
        fail_clone=False,
        custom_cxx=False,
        compiler=True,
        fail_patch=False,
        build_changes_source=False,
        patched=False,
    ):
        with tempfile.TemporaryDirectory(prefix="dual-kvaf-install-") as directory:
            root = Path(directory)
            scripts, binaries = root / "scripts", root / "bin"
            scripts.mkdir()
            binaries.mkdir()
            source = ROOT / "scripts"
            for name in ("install_kvaf.sh", "install_kvaf_dual_runtime.sh"):
                (scripts / name).write_bytes((source / name).read_text(encoding="utf-8").encode())

            def executable(name, body):
                path = binaries / name
                path.write_bytes(("#!/usr/bin/env bash\n" + body).encode())
                path.chmod(0o755)

            helper = root / "build-template.sh"
            helper.write_bytes(
                b'echo "BUILD $0 $*" >> "$CALLS"\n'
                b'if [[ "${1:-}" == npu && "${2:-}" != --check-kernel ]]; then\n'
                b'  "$KVAF_AICPU_CXX" -std=c++17 -c "input with spaces.cc" -o output.o\n'
                b'  if [[ "$BUILD_CHANGES_SOURCE" == 1 ]]; then echo changed > "$(dirname "$0")/local.cpp"; fi\n'
                b"fi\n"
            )
            cann_template = root / "cann-root-template.sh"
            cann_template.write_bytes(b'kvaf_find_cann_root() { printf "%s\\n" "$TEST_CANN_ROOT"; }\n')
            cann = root / "cann with spaces"
            default_cxx = cann / "toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++"
            default_cxx.parent.mkdir(parents=True)
            chosen_cxx = root / "custom compiler" if custom_cxx else default_cxx
            if compiler:
                chosen_cxx.write_bytes(b'#!/usr/bin/env bash\nprintf "CXX <%s>\\n" "$@" >> "$CALLS"\n')
                chosen_cxx.chmod(0o755)
            executable(
                "git",
                'echo "GIT $*" >> "$CALLS"\ncase "$*" in\n'
                ' clone*) target="${@: -1}"; '
                'if [[ "$FAIL_CLONE" == all || "${target##*/}" == "$FAIL_CLONE" ]]; then '
                'echo "clone failed" >&2; exit 9; fi; '
                'mkdir -p "$target/csrc/operators/lidu" "$target/scripts/patches"; '
                'touch "$target/scripts/patches/kvaf-aiv-direct-get-capacity.patch"; '
                'cp "$BUILD_TEMPLATE" "$target/build.sh"; '
                'cp "$CANN_TEMPLATE" "$target/scripts/cann_root.sh"; '
                'cp "$BUILD_TEMPLATE" "$target/csrc/operators/lidu/build_lidu_fused_batch_get_prepare_mtp.sh" ;;\n'
                ' *"status --porcelain"*) if [[ -f "$2/local.cpp" ]]; then echo " M local.cpp"; fi; '
                'if [[ -f "$2/capacity-applied" ]]; then echo " M runtime/include/peer_execution_resources.h"; fi ;;\n'
                ' *"diff --binary HEAD"*) if [[ -f "$2/capacity-applied" ]]; then echo "base capacity fix"; fi; '
                'if [[ -f "$2/local.cpp" ]]; then cat "$2/local.cpp"; fi ;;\n'
                ' *"rev-parse HEAD"*) cat "$2/revision" ;;\n'
                ' *"diff --quiet"*|*"diff --cached --quiet"*) [[ ! -f "$2/local.cpp" ]] ;;\n'
                ' *"apply --cached "*kvaf-aiv-direct-get-capacity.patch) ;;\n'
                ' *"apply --reverse --check "*kvaf-aiv-direct-get-capacity.patch) '
                '[[ -f "$2/capacity-applied" ]] ;;\n'
                ' *"apply --check "*kvaf-aiv-direct-get-capacity.patch) '
                'if [[ "$FAIL_PATCH" == 1 ]]; then echo "capacity patch rejected" >&2; exit 10; fi ;;\n'
                ' *"apply "*kvaf-aiv-direct-get-capacity.patch) touch "$2/capacity-applied" ;;\n'
                ' *apply*|*reset*|*clean*) echo "SDK mutation is forbidden" >&2; exit 99 ;;\n'
                "esac\n",
            )
            executable(
                "python3",
                'if [[ "$*" == "-m pip "* ]]; then echo "PIP $*" >> "$CALLS"; exit 0; fi\n'
                'body="$(cat)"\nif [[ "$body" == *"import torch_npu"* ]]; then exit 0; fi\n'
                'printf "%s" "$body" | "$REAL_PYTHON" "$@"\n',
            )
            if existing:
                dependency = root / "third_party" / existing
                (dependency / "csrc/operators/lidu").mkdir(parents=True)
                (dependency / "scripts").mkdir()
                (dependency / "scripts/patches").mkdir()
                (dependency / "scripts/patches/kvaf-aiv-direct-get-capacity.patch").touch()
                (dependency / "scripts/cann_root.sh").write_bytes(cann_template.read_bytes())
                (dependency / "build").mkdir()
                (dependency / "build/old.so").write_bytes(b"old compiled output")
                revision = {
                    "KVAF": "813f1750a50b7e6c92d5f5397f2fbc05befef6da",
                    "KVIP": "d6cfd392f722dd3f96ef6e05175f503aac511dbb",
                }[existing]
                (dependency / "revision").write_text(revision if current else "older-revision")
                (dependency / "build.sh").write_bytes(helper.read_bytes())
                (dependency / "csrc/operators/lidu/build_lidu_fused_batch_get_prepare_mtp.sh").write_bytes(
                    helper.read_bytes()
                )
                if modified:
                    (dependency / "local.cpp").write_text("untouched")
                if patched:
                    (dependency / "capacity-applied").touch()
            calls = root / "calls"
            shell_bin = binaries.as_posix()
            if os.name == "nt":
                shell_bin = "/" + shell_bin[0].lower() + shell_bin[2:]
            env = dict(
                os.environ,
                TEST_BIN=shell_bin,
                CALLS=calls.as_posix(),
                BUILD_TEMPLATE=helper.as_posix(),
                CANN_TEMPLATE=cann_template.as_posix(),
                TEST_CANN_ROOT=cann.as_posix(),
                REAL_PYTHON=Path(sys.executable).as_posix(),
                FAIL_CLONE="all" if fail_clone is True else str(fail_clone),
                FAIL_PATCH="1" if fail_patch else "0",
                BUILD_CHANGES_SOURCE="1" if build_changes_source else "0",
            )
            env.pop("KVAF_AICPU_CXX", None)
            if custom_cxx:
                env["KVAF_AICPU_CXX"] = chosen_cxx.as_posix()
            result = subprocess.run(
                [
                    BASH,
                    "-c",
                    'export PATH="$TEST_BIN:$PATH"; exec bash "$@"',
                    "installer-test",
                    str(scripts / "install_kvaf.sh"),
                    "--dual-runtime",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            metadata = root / "third_party/KVIP/build/dependencies.json"
            state = json.loads(metadata.read_text()) if metadata.exists() else None
            wrapper = root / "third_party/KVAF/build-npu/kvaf-aicpu-cxx-with-cstdio"
            if wrapper.exists():
                self.assertIn("-include cstdio", wrapper.read_text())
            if existing:
                backups = list((root / "third_party").glob(f"{existing}-backup.*/{existing}"))
                before_sdk = fail_clone in (True, "KVIP") and existing == "KVAF"
                should_backup = (modified or not current) and not before_sdk
                self.assertEqual(len(backups), int(should_backup))
                preserved = backups[0] if should_backup else dependency
                self.assertEqual((preserved / "build/old.so").read_bytes(), b"old compiled output")
                self.assertEqual((preserved / "revision").read_text(), revision if current else "older-revision")
                if modified:
                    self.assertEqual((preserved / "local.cpp").read_text(), "untouched")
                if should_backup:
                    self.assertIn("Previous dependency preserved:", result.stdout)
            return result, calls.read_text(), state

    def test_builds_sdk_with_only_the_base_capacity_fix_before_compiling(self):
        result, calls, metadata = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("813f1750a50b7e6c92d5f5397f2fbc05befef6da", calls)
        self.assertIn("d6cfd392f722dd3f96ef6e05175f503aac511dbb", calls)
        self.assertIn(" cpu", calls)
        self.assertIn(" npu", calls)
        self.assertIn("--check-kernel", calls)
        self.assertIn("build_lidu_fused_batch_get_prepare_mtp.sh", calls)
        self.assertNotIn("/KVIP/scripts/build", calls)
        applications = [line for line in calls.splitlines() if " apply " in line and " --reverse " not in line]
        self.assertEqual(len(applications), 2)
        self.assertTrue(all(line.endswith("kvaf-aiv-direct-get-capacity.patch") for line in applications))
        self.assertIn("apply --check", applications[0])
        self.assertLess(calls.index(applications[1]), calls.index("BUILD "))
        for value in ("-include", "cstdio", "-std=c++17", "input with spaces.cc", "-o", "output.o"):
            self.assertIn(f"CXX <{value}>", calls)
        self.assertEqual(metadata["transport"], "urma")

    def test_preserves_modified_external_sources(self):
        for name in ("KVAF", "KVIP"):
            with self.subTest(dependency=name):
                result, calls, metadata = self.install(existing=name, modified=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"{name}-backup.", result.stdout)
                self.assertIn("kvaf-aiv-direct-get-capacity.patch", calls)
                self.assertEqual(metadata["transport"], "urma")

    def test_preserves_other_revisions_and_compiled_outputs(self):
        result, calls, metadata = self.install(existing="KVAF", current=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("KVAF-backup.", result.stdout)
        self.assertEqual(metadata["transport"], "urma")

    def test_reuses_clean_matching_checkout(self):
        result, calls, metadata = self.install(existing="KVAF")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Previous dependency preserved:", result.stdout)
        self.assertNotIn("clone --no-checkout https://gitcode.com/CacheOS/KVAF.git", calls)
        self.assertEqual(metadata["transport"], "urma")

    def test_reuses_matching_checkout_with_only_the_base_patch(self):
        result, calls, metadata = self.install(existing="KVAF", patched=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Previous dependency preserved:", result.stdout)
        self.assertNotIn("clone --no-checkout https://gitcode.com/CacheOS/KVAF.git", calls)
        self.assertNotIn(" apply --check ", calls)
        self.assertEqual(metadata["transport"], "urma")

    def test_preserves_other_changes_even_with_the_base_patch(self):
        result, calls, _ = self.install(existing="KVAF", patched=True, modified=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Previous dependency preserved:", result.stdout)
        self.assertIn("clone --no-checkout https://gitcode.com/CacheOS/KVAF.git", calls)

    @unittest.skipUnless(shutil.which("git"), "Git is required")
    def test_patch_reuse_checks_real_worktree_without_changing_its_index(self):
        source = (ROOT / "scripts/install_kvaf_dual_runtime.sh").read_text(encoding="utf-8")
        start = source.index("has_only_capacity_patch() (")
        function = source[start : source.index("\n)\n", start) + 3]
        with tempfile.TemporaryDirectory(prefix="capacity-patch-check-") as directory:
            root = Path(directory)
            sdk = root / "sdk"
            sdk.mkdir()

            def git(*args):
                return subprocess.run(["git", "-C", str(sdk), *args], check=True, capture_output=True, text=True)

            git("init", "-q")
            target = sdk / "source.txt"
            target.write_bytes(b"original\n")
            git("add", "source.txt")
            git(
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "fixture",
            )
            patch = root / "capacity.patch"
            patch.write_bytes(
                b"diff --git a/source.txt b/source.txt\n--- a/source.txt\n+++ b/source.txt\n"
                b"@@ -1 +1 @@\n-original\n+patched\n"
            )
            env = dict(os.environ, sdk=sdk.as_posix(), capacity_patch=patch.as_posix())

            def check(expected):
                index = sdk / ".git/index"
                before = index.read_bytes()
                result = subprocess.run(
                    [BASH, "-c", function + "\nhas_only_capacity_patch"], env=env, capture_output=True, text=True
                )
                self.assertEqual(result.returncode == 0, expected, result.stderr)
                self.assertEqual(index.read_bytes(), before)

            check(False)  # Clean sources do not contain the expected patch yet.
            git("apply", str(patch))
            check(True)
            target.write_bytes(b"patched\nuser edit\n")
            check(False)
            target.write_bytes(b"patched\n")
            extra = sdk / "user.txt"
            extra.write_bytes(b"preserve\n")
            check(False)
            extra.unlink()
            git("add", "source.txt")
            check(False)  # Staged changes belong to the user, even if identical.

    def test_clone_failure_keeps_original_sources_and_binaries(self):
        result, calls, metadata = self.install(existing="KVAF", modified=True, fail_clone=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("clone failed", result.stderr)
        self.assertNotIn("BUILD ", calls)
        self.assertIsNone(metadata)

    def test_sdk_clone_failure_keeps_its_backup_and_stops_before_building(self):
        result, calls, metadata = self.install(existing="KVAF", modified=True, fail_clone="KVAF")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("clone failed", result.stderr)
        self.assertIn("Previous dependency preserved:", result.stdout)
        self.assertNotIn("BUILD ", calls)
        self.assertIsNone(metadata)

    def test_preserves_custom_aicpu_compiler(self):
        result, calls, metadata = self.install(custom_cxx=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CXX <-include>", calls)
        self.assertEqual(metadata["transport"], "urma")

    def test_missing_compiler_stops_before_building(self):
        result, calls, metadata = self.install(compiler=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("original executable AICPU compiler", result.stderr)
        self.assertNotIn("BUILD ", calls)
        self.assertIsNone(metadata)

    def test_rejected_base_patch_stops_before_building(self):
        result, calls, metadata = self.install(fail_patch=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("capacity patch rejected", result.stderr)
        self.assertNotIn("BUILD ", calls)
        self.assertIsNone(metadata)

    def test_build_changes_beyond_the_base_patch_are_rejected(self):
        result, calls, _ = self.install(build_changes_source=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Build changed source files", result.stderr)


if __name__ == "__main__":
    unittest.main()
