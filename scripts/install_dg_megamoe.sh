#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Install the external DeepGEMM-Ascend MegaMoE operators.
# Needed when VLLM_ASCEND_ENABLE_DG_MEGAMOE=1 (W4A4 DG MegaMoe path); the CANN
# MegaMoe path does not use it. Mirrors scripts/install_kvip.sh: the dependency
# is cloned into third_party/ at a pinned revision, the vllm-ascend overlay in
# csrc/moe/deepgemm_mega_moe/op_kernel/ is applied, and the extension is built
# in place. vllm-ascend then imports that build ahead of any installed deep_gemm.
#
# Build prerequisites are handled by this script (no manual pip/dnf steps):
#   * DeepGEMM's setup.py imports tree-sitter at module import time and needs
#     the QueryCursor API (tree-sitter >= 0.23) plus tree-sitter-cpp. Images may
#     ship an older tree-sitter pinned by another package, so a usable pair is
#     installed into third_party/deepgemm_build_deps and put on PYTHONPATH for
#     the build only; system site-packages are left untouched.
#   * The C++ compiler must support C++20 <format> (GCC >= 13) and elfutils
#     headers. Images shipping gcc 12 cannot compile <format>; build.sh probes
#     gcc-toolset-14 / CANN hcc / system g++ and picks the first one that
#     compiles (installing elfutils-devel automatically for the hcc route).
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dg_dir="$repo_dir/third_party/DeepGEMM-Ascend"
dg_url="${DG_MEGAMOE_REPO_URL:-https://github.com/deepseek-ai/DeepGEMM-Ascend.git}"
dg_branch="${DG_MEGAMOE_BRANCH:-main}"
dg_revision="${DG_MEGAMOE_REVISION:-fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7}"
source_only=false
checkout_dir=""
jobs="${MAX_JOBS:-}"
while (( $# )); do
    case "$1" in
        --source-only) source_only=true ;;
        --checkout)
            if (( $# < 2 )) || [[ ! -d "$2" ]]; then
                echo "--checkout requires an existing DeepGEMM-Ascend checkout directory" >&2
                exit 2
            fi
            checkout_dir="$(cd "$2" && pwd)"
            shift ;;
        --jobs)
            if (( $# < 2 )) || ! [[ "$2" =~ ^[0-9]+$ ]]; then
                echo "--jobs requires a positive integer" >&2
                exit 2
            fi
            jobs="$2"
            shift ;;
        --help|-h)
            echo "Usage: bash scripts/install_dg_megamoe.sh [--source-only] [--checkout DIR] [--jobs N]"
            echo "  Clones DeepGEMM-Ascend @ $dg_revision into third_party/DeepGEMM-Ascend,"
            echo "  overlays csrc/moe/deepgemm_mega_moe/op_kernel/, and builds deep_gemm._C in place."
            echo "  Build prerequisites (tree-sitter >= 0.23 + tree-sitter-cpp, ninja, a GCC >= 13"
            echo "  or CANN hcc compiler with elfutils headers) are installed automatically."
            echo "  Env: DG_MEGAMOE_REPO_URL / DG_MEGAMOE_BRANCH / DG_MEGAMOE_REVISION / MAX_JOBS / CC / CXX."
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

# True when the Python that runs setup.py can import what scripts/generate_pyi.py
# needs. $1 optionally prepends a directory to PYTHONPATH.
py_build_deps_ok() {
    local path="${PYTHONPATH:-}"
    if [[ -n "${1:-}" ]]; then
        path="$1${path:+:$path}"
    fi
    PYTHONPATH="$path" python3 - >/dev/null 2>&1 <<'PY'
from tree_sitter import Language, Node, Parser, Query, QueryCursor
import tree_sitter_cpp
PY
}

ensure_python_deps() {
    if ! command -v ninja >/dev/null 2>&1; then
        echo "[dgmegamoe] installing ninja (used by torch cpp_extension)"
        if ! python3 -m pip install --disable-pip-version-check --no-input ninja; then
            echo "[dgmegamoe] error: 'python3 -m pip install ninja' failed." >&2
            exit 1
        fi
    fi
    local deps_dir="$repo_dir/third_party/deepgemm_build_deps"
    if py_build_deps_ok; then
        return 0
    fi
    if ! py_build_deps_ok "$deps_dir"; then
        echo "[dgmegamoe] installing tree-sitter + tree-sitter-cpp into $deps_dir"
        if ! python3 -m pip install --disable-pip-version-check --no-input \
                --target "$deps_dir" --upgrade tree-sitter tree-sitter-cpp; then
            echo "[dgmegamoe] error: 'python3 -m pip install --target $deps_dir tree-sitter tree-sitter-cpp' failed." >&2
            echo "[dgmegamoe]        DeepGEMM's setup.py imports tree-sitter to generate stubs." >&2
            exit 1
        fi
        if ! py_build_deps_ok "$deps_dir"; then
            echo "[dgmegamoe] error: tree-sitter in $deps_dir is still unusable (QueryCursor / tree_sitter_cpp missing)." >&2
            exit 1
        fi
    fi
    export PYTHONPATH="$deps_dir${PYTHONPATH:+:$PYTHONPATH}"
    echo "[dgmegamoe] using tree-sitter from $deps_dir (PYTHONPATH)"
}

if [[ -n "$checkout_dir" ]]; then
    dg_dir="$checkout_dir"
else
    mkdir -p "$repo_dir/third_party"
    if [[ -d "$dg_dir/.git" || -f "$dg_dir/.git" ]] &&
       [[ "$(git -C "$dg_dir" rev-parse HEAD)" == "$dg_revision" ]]; then
        echo "DeepGEMM-Ascend source ready: $dg_dir @ $dg_revision"
    else
        if [[ -e "$dg_dir" || -L "$dg_dir" ]]; then
            backup="$(mktemp -d "$repo_dir/third_party/DeepGEMM-Ascend-backup.XXXXXX")"
            mv "$dg_dir" "$backup/DeepGEMM-Ascend"
            echo "Previous DeepGEMM-Ascend preserved: $backup/DeepGEMM-Ascend"
        fi
        git clone --no-checkout --branch "$dg_branch" "$dg_url" "$dg_dir"
        git -C "$dg_dir" checkout --detach "$dg_revision"
        echo "DeepGEMM-Ascend source ready: $dg_dir @ $dg_revision"
    fi
fi
# Submodules: DeepJIT and magic_enum are headers the extension compiles against.
# third-party/clangd-ascend only serves the editor (clangd), so it is skipped.
if [[ -f "$dg_dir/.gitmodules" ]] &&
   [[ ! -f "$dg_dir/third-party/deep-jit/include/deep_jit/python_api.hpp" ||
      ! -f "$dg_dir/third-party/magic_enum/include/magic_enum.hpp" ]]; then
    git -C "$dg_dir" submodule update --init --recursive third-party/deep-jit third-party/magic_enum
fi
# Overlay our op_kernel/ files (only the ones that differ from the pin).
cp -a "$repo_dir/csrc/moe/deepgemm_mega_moe/op_kernel/." "$dg_dir/"
if [[ "$source_only" == true ]]; then
    echo "DeepGEMM-Ascend source + op_kernel overlay ready: $dg_dir"
    exit 0
fi
if [[ -n "$jobs" ]]; then
    export MAX_JOBS="$jobs"
fi
ensure_python_deps
bash "$repo_dir/csrc/moe/deepgemm_mega_moe/build.sh" "$dg_dir"
echo "DeepGEMM-Ascend MegaMoE ready: $dg_dir"
echo "vllm-ascend picks it up automatically while VLLM_ASCEND_ENABLE_DG_MEGAMOE=1 (third_party/DeepGEMM-Ascend goes ahead of any installed deep_gemm)."
