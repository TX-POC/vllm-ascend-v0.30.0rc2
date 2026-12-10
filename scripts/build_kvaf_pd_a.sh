#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail

usage() {
    echo "Usage: bash scripts/build_kvaf_pd_a.sh (--full|--sdk-only) [--vllm-source PATH] [--remove-stale-headers] [--with-decode-kernels] [--use-local-sources]"
    echo "Use the matching CANN/ATB environment inside the A-node container. --full uses installed vLLM unless --vllm-source is given."
    echo "Applies the pinned KVAF/KVIP compatibility patches to the selected checkouts."
    echo "--with-decode-kernels builds the release KVIP LIDU and enables AICPU GatherRead in the PD SDK."
    echo "--use-local-sources builds the KVAF_PD_SDK_ROOT and KVAF_PD_KVIP_ROOT sources as supplied with --with-decode-kernels."
}

fail() { printf '%s\n' "$*" >&2; exit 1; }

mode=${1:-}
case "$mode" in
    --full|--sdk-only) shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
remove_stale=false
with_decode_kernels=false
use_local_sources=false
vllm_source=
while (( $# )); do
    case "$1" in
        --remove-stale-headers) remove_stale=true ;;
        --with-decode-kernels) with_decode_kernels=true ;;
        --use-local-sources) use_local_sources=true ;;
        --vllm-source)
            [[ "$mode" == --full && $# -ge 2 && -f "$2/pyproject.toml" ]] ||
                fail "--vllm-source requires a vLLM checkout and --full"
            vllm_source=$(realpath "$2")
            shift ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=scripts/kvaf_dependency_versions.sh
source "$root/scripts/kvaf_dependency_versions.sh"
base=$(dirname "$root")
kvaf=${KVAF_PD_SDK_ROOT:-$base/KVAF}
kvip=${KVAF_PD_KVIP_ROOT:-$base/KVIP}
if [[ "$with_decode_kernels" == true ]]; then
    kvaf=${KVAF_PD_SDK_ROOT:-$base/KVAF-pd-decode}
    kvip=${KVAF_PD_KVIP_ROOT:-$base/KVIP-pd-decode}
fi
if [[ "$use_local_sources" == true ]]; then
    [[ "$with_decode_kernels" == true && "$remove_stale" == false ]] ||
        fail "--use-local-sources requires --with-decode-kernels and is incompatible with --remove-stale-headers"
    [[ -n ${KVAF_PD_SDK_ROOT:-} && -r "$kvaf/build.sh" && -r "$kvaf/bindings/verify_python_binding.py" ]] ||
        fail "Set KVAF_PD_SDK_ROOT to a prepared PD-capable KVAF source directory"
    [[ -n ${KVAF_PD_KVIP_ROOT:-} && -r "$kvip/scripts/env.sh" &&
        -r "$kvip/csrc/operators/lidu/build_lidu_fused_batch_get_prepare_mtp.sh" ]] ||
        fail "Set KVAF_PD_KVIP_ROOT to a KVIP source directory with the PD Decode LIDU build entry"
fi
python_bin=${KVAF_PD_PYTHON:-/usr/local/python3.12.13/bin/python3}
python_bin=$(command -v "$python_bin") || fail "Python interpreter not found"
# Preserve virtual environments entered through a symlink.
python_bin="$(cd -- "$(dirname -- "$python_bin")" && pwd)/$(basename -- "$python_bin")"
jobs=${KVAF_PD_BUILD_JOBS:-2}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || fail "KVAF_PD_BUILD_JOBS must be a positive integer"
export ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann-9.2.0}
if [[ -f "$ASCEND_CANN_PACKAGE_PATH/set_env.sh" ]]; then
    source "$ASCEND_CANN_PACKAGE_PATH/set_env.sh"
elif [[ -f "$ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash" ]]; then
    source "$ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash"
fi
test -r "$ASCEND_CANN_PACKAGE_PATH/include/acl/acl.h" || fail "Missing CANN ACL headers under $ASCEND_CANN_PACKAGE_PATH"
cd "$root"
if [[ "$mode" == --full ]]; then
    "$python_bin" -c 'import torch, torch_npu'
fi

# The official archive is optional when the system or an explicit include directory provides Boost.
boost_header=boost/property_tree/json_parser.hpp
if [[ -n ${BOOST_INCLUDEDIR:-} ]]; then
    include="$BOOST_INCLUDEDIR"
elif [[ -n ${BOOST_ROOT:-} ]]; then
    include="$BOOST_ROOT/include"
elif [[ -r "/usr/include/$boost_header" ]]; then
    include=/usr/include
else
    include="$base/build-deps/boost-1.83/include"
    if [[ ! -r "$include/$boost_header" ]]; then
        archive=${KVAF_PD_BOOST_ARCHIVE:-$base/boost_1_83_0.tar.gz}
        [[ -r "$archive" ]] || fail "Set BOOST_INCLUDEDIR or provide the official Boost 1.83.0 archive at $archive"
        printf '%s  %s\n' c0685b68dd44cc46574cce86c4e17c0f611b15e195be9848dfd0769a0a207628 "$archive" | sha256sum -c -
        mkdir -p "$include"
        tar -xzf "$archive" -C "$include" --strip-components=1 boost_1_83_0/boost
    fi
fi
[[ -r "$include/$boost_header" && -r "$include/boost/version.hpp" ]] || fail "Boost headers missing under $include"

checkout() {
    local path=$1 url=$2 expected=$3 actual
    if [[ ! -e "$path" ]]; then
        git clone --no-checkout --branch main "$url" "$path"
        git -C "$path" switch --detach "$expected"
    fi
    actual=$(git -C "$path" rev-parse HEAD)
    [[ "$actual" == "$expected" ]] || fail "$path has $actual; expected $expected"
}

if [[ "$use_local_sources" == false ]]; then
    checkout "$kvaf" "$kvaf_repository" "$kvaf_revision"
    legacy_kvip="$kvip"
    if [[ "$with_decode_kernels" == true ]]; then
        checkout "$kvip" "$kvip_repository" "$kvip_release_revision"
        legacy_kvip="$root/third_party/KVIP-pd-patches"
        mkdir -p "$(dirname "$legacy_kvip")"
    fi
    checkout "$legacy_kvip" "$kvip_repository" "$kvip_revision"
    legacy_kvip=$(realpath "$legacy_kvip")
else
    printf 'Building local PD sources as supplied\n  KVAF: %s\n  KVIP: %s\n' "$kvaf" "$kvip"
fi
kvaf=$(realpath "$kvaf")
kvip=$(realpath "$kvip")
build="$kvaf/build-npu"
export PYTHON="$python_bin"

if [[ "$remove_stale" == true ]]; then
    remove_untracked_header() {
        local file=$1 patch=$2
        shift 2
        [[ -f "$kvaf/$file" ]] || return 0
        if git -C "$kvaf" apply "$@" --reverse --check "$patch" 2>/dev/null; then
            return 0
        fi
        [[ "$(git -C "$kvaf" status --porcelain --untracked-files=all -- "$file")" == "?? $file" ]] ||
            fail "Refusing to remove tracked file $file"
        rm -- "$kvaf/$file"
        printf 'Removed stale patch header %s\n' "$file"
    }
    remove_untracked_header access_operator/algorithms/get/direct/urma_aiv/include/kvaf_batch_get_device.h \
        "$legacy_kvip/scripts/patches/kvaf-main-fused-device.patch"
    remove_untracked_header access_operator/include/ubmem/fused_batch_get_device.h \
        "$legacy_kvip/patches/kvaf-ubmem-device-get.patch" '--include=access_operator/include/ubmem/*'
fi

if [[ "$use_local_sources" == false ]]; then
    bash scripts/install_kvip.sh --main-kvaf "$legacy_kvip" "$kvaf" --source-only
fi

if [[ "$mode" == --full ]]; then
    "$python_bin" -m pip install 'setuptools>=77.0.3,<81.0.0' 'setuptools-scm>=8' 'setuptools-rust>=1.9.0' 'pybind11>=2.13'
    if [[ -n "$vllm_source" ]]; then
        VLLM_TARGET_DEVICE=empty "$python_bin" -m pip install --no-deps --no-build-isolation -e "$vllm_source"
    fi
    "$python_bin" -c 'import vllm'
    "$python_bin" -m pip install --no-deps --no-build-isolation -e "$root"
fi

if [[ "$with_decode_kernels" == true ]]; then
    export BOOST_INCLUDEDIR="$include"
    export CMAKE_INCLUDE_PATH="$include${CMAKE_INCLUDE_PATH:+:$CMAKE_INCLUDE_PATH}"
    # The SDK's NPU build also installs its matching AICPU device kernels.
    (
        cmake() {
            local -a args=()
            local arg
            for arg in "$@"; do
                if [[ "$arg" == -DBUILD_TESTING=ON ]]; then arg=-DBUILD_TESTING=OFF; fi
                args+=("$arg")
            done
            command cmake "${args[@]}"
        }
        export -f cmake
        bash "$kvaf/build.sh" npu --jobs "$jobs" --build-dir "$build"
    )
    NANOVLLM_A5_OPS_PYTHON="$python_bin" NANOVLLM_A5_OPS_BUILD_JOBS="$jobs" \
        bash "$kvip/csrc/operators/lidu/build_lidu_fused_batch_get_prepare_mtp.sh"
    mkdir -p "$kvip/build"
    "$python_bin" - "$kvip/build/dependencies.json" "$build" <<'PYDEPS'
import json
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps({"kvaf_build_dir": sys.argv[2], "transport": "urma"}) + "\n")
PYDEPS
else
    # Keep the existing PD SDK-only/AIV build and its original ABI.
    pybind_dir=$("$python_bin" -m pybind11 --cmakedir)
    cmake -S "$kvaf" -B "$build" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF \
        -DKVAF_BUILD_PYTHON=ON -DKVAF_BUILD_REMOTE_CPU_SERVICE=OFF \
        -DKVAF_ENABLE_AIV_BATCH_GET=ON -DKVAF_ENABLE_AIV_BATCH_PUT=ON \
        -DKVAF_ENABLE_AICPU_URMA=OFF -DKVAF_ENABLE_AICPU_CPU_PUSH=OFF \
        -DKVAF_ENABLE_CPU_OFFLOAD=ON -DKVAF_ENABLE_NPU_PULL=ON \
        -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH" -DBoost_INCLUDE_DIR="$include" \
        -DPython_EXECUTABLE="$python_bin" -DPython3_EXECUTABLE="$python_bin" -Dpybind11_DIR="$pybind_dir"
    cmake --build "$build" --config RelWithDebInfo --parallel "$jobs"
    bash scripts/install_kvip.sh --main-kvaf "$kvip" "$kvaf" --skip-kvaf-build
fi
test -f "$build/bin/kvaf_execute_batch_get_raw_addr_kernels.o"
export PYTHONPATH="$build/python${PYTHONPATH:+:$PYTHONPATH}"
"$python_bin" "$kvaf/bindings/verify_python_binding.py" --require-npu --require-offload --require-raw
"$python_bin" -c 'from pathlib import Path
import sys
import kvaf
assert Path(kvaf.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
assert kvaf.NpuPullOptions(verify_completion=True).verify_completion
assert hasattr(kvaf.NpuRuntime, "initialize_parallel_cpu_pull")
assert hasattr(kvaf.NpuRuntime, "prepare_parallel_cpu_pull")
print("PD_SDK_IMPORT_OK", kvaf.__file__)' "$build/python"
if [[ "$mode" == --full ]]; then
    "$python_bin" -c 'import vllm, kvaf
from vllm_ascend.distributed.kv_transfer.kvaf.pd.connector import PDKVoffloadConnector
print("PD_SOURCE_INSTALL_OK", vllm.__version__, kvaf.__file__)'
fi
printf 'KVAF_PD_BUILD_DIR=%s\nKVAF_PD_KVIP_ROOT=%s\n' "$build" "$kvip"
