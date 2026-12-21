#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail

usage() {
    echo "Usage: bash scripts/build_kvaf_pd_a.sh (--full|--sdk-only) [--vllm-source PATH] [--remove-stale-headers] [--with-decode-kernels] [--use-local-sources] [--with-lifetch] [--with-gather-deadline] [--start-d SCRIPT]"
    echo "Use the matching CANN/ATB environment inside the A-node container. --full uses installed vLLM unless --vllm-source is given."
    echo "Applies the pinned KVAF/KVIP compatibility patches to the selected checkouts."
    echo "--with-decode-kernels builds the release KVIP LIDU and enables AICPU GatherRead in the PD SDK."
    echo "--use-local-sources selects KVAF_PD_SDK_ROOT and KVAF_PD_KVIP_ROOT instead of pinned checkouts."
    echo "--with-lifetch prepares the D-side LIFetchV2 interfaces and verifies the compiled SDK."
    echo "--with-gather-deadline applies KVIP's GatherRead progress deadline and installs the D AICPU package."
    echo "Use --sdk-only --use-local-sources --with-gather-deadline for an existing D build. Add --with-decode-kernels for a fresh build."
    echo "For an existing local D build, use --sdk-only --use-local-sources --with-lifetch to rebuild only the binding and its dependencies."
    echo "--start-d SCRIPT starts D after verification. With --with-lifetch, a BatchGet launcher is copied to *_lifetch.sh."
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
with_lifetch=false
with_gather_deadline=false
start_d=
vllm_source=
while (( $# )); do
    case "$1" in
        --remove-stale-headers) remove_stale=true ;;
        --with-decode-kernels) with_decode_kernels=true ;;
        --use-local-sources) use_local_sources=true ;;
        --with-lifetch) with_lifetch=true ;;
        --with-gather-deadline) with_gather_deadline=true ;;
        --start-d)
            [[ $# -ge 2 && -f "$2" && -r "$2" ]] || fail "--start-d requires a readable D launch script"
            start_d=$(realpath "$2")
            bash -n "$start_d"
            shift ;;
        --vllm-source)
            [[ "$mode" == --full && $# -ge 2 && -f "$2/pyproject.toml" ]] ||
                fail "--vllm-source requires a vLLM checkout and --full"
            vllm_source=$(realpath "$2")
            shift ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

if [[ "$with_gather_deadline" == true && "$use_local_sources" != true ]]; then
    fail "--with-gather-deadline requires --use-local-sources (e.g. KVAF e10e16b3 and KVIP f47025e). The pinned PD kernel is incompatible."
fi
local_rebuild=false
if [[ "$with_decode_kernels" == false && ( "$with_lifetch" == true || "$with_gather_deadline" == true ) ]]; then
    [[ "$mode" == --sdk-only && "$use_local_sources" == true ]] ||
        fail "Use --with-decode-kernels or an existing --sdk-only --use-local-sources build for LIFetch or GatherRead"
    local_rebuild=true
fi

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
    [[ "$with_decode_kernels" == true || "$local_rebuild" == true ]] ||
        fail "--use-local-sources requires --with-decode-kernels or --sdk-only with --with-lifetch or --with-gather-deadline"
    [[ "$remove_stale" == false ]] || fail "--use-local-sources is incompatible with --remove-stale-headers"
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

if [[ -n "$start_d" && ( "$with_lifetch" == true || "$with_gather_deadline" == true ) ]]; then
    if [[ "$with_lifetch" == true ]]; then
        # Accept the repository launcher and deployments using a literal JSON value.
        backend_var='^([[:space:]]*kvaf_decode_backend=)(batch_get|li_fetch)([[:space:]]|$)'
        backend_json='^([[:space:]]*"decode_backend"[[:space:]]*:[[:space:]]*)"(batch_get|li_fetch)"'
        [[ $(grep -Ec "$backend_var|$backend_json" "$start_d") == 1 ]] ||
            fail "Expected one kvaf_decode_backend assignment or literal decode_backend setting in $start_d"
    fi
    # A launcher with fixed export paths must use the artifacts we are about to verify.
    check_launcher_path() {
        local path
        path=$(sed -n "s/^export $1=//p" "$start_d" | tr -d "\"'")
        [[ "$path" != /* || "$(realpath -m "$path")" == "$(realpath -m "$2")" ]] ||
            fail "$start_d sets $1=$path, expected $2"
    }
    check_launcher_path KVAF_PD_BUILD_DIR "$kvaf/build-npu"
    check_launcher_path KVAF_PD_KVIP_ROOT "$kvip"
fi

# The official archive is optional when the system or an explicit include directory provides Boost.
boost_header=boost/property_tree/json_parser.hpp
if [[ "$local_rebuild" == true ]]; then
    # Reuse the configured build's include paths. Do not unpack or install dependencies.
    cache="$kvaf/build-npu/CMakeCache.txt"
    [[ -r "$cache" ]] || fail "Missing $cache. Build with --with-decode-kernels first."
    source_dir=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$cache")
    [[ -d "$source_dir" && "$source_dir" -ef "$kvaf" ]] || fail "CMake build tree belongs to $source_dir, expected $kvaf"
elif [[ -n ${BOOST_INCLUDEDIR:-} ]]; then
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
[[ "$local_rebuild" == true || ( -r "$include/$boost_header" && -r "$include/boost/version.hpp" ) ]] ||
    fail "Boost headers missing under $include"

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
    printf 'Building local PD sources\n  KVAF: %s\n  KVIP: %s\n' "$kvaf" "$kvip"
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

# The KVIP patch also modifies a test renamed in the PD SDK. Apply only the
# device source, independently of whether the LIFetch host ABI is already ready.
prepare_gather_deadline() {
    local src=access_operator/algorithms/get/gather/urma_aicpu/kernel/gather_read.cc
    local patch="$kvip/scripts/patches/kvaf-gather-progress-deadline.patch"
    local cached_cann
    [[ -r "$kvaf/$src" && -r "$patch" && -r "$gather_installer" && -r "$kvaf/scripts/cann_root.sh" ]] ||
        fail "Missing GatherRead SDK sources, installer or $patch"
    # shellcheck source=/dev/null
    source "$kvaf/scripts/cann_root.sh"
    gather_cann=$(kvaf_find_cann_root)
    if [[ "$local_rebuild" == true ]]; then
        grep -qx 'KVAF_ENABLE_AICPU_URMA:BOOL=ON' "$cache" ||
            fail "AICPU URMA is not enabled in $cache. Rebuild with --with-decode-kernels."
        cached_cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$cache")
        [[ "$cached_cann" -ef "$gather_cann" ]] ||
            fail "CMake uses CANN $cached_cann, expected $gather_cann. Rebuild with --with-decode-kernels."
    fi
    # git apply --include can succeed even if no path matched.
    grep -Fxq "+++ b/$src" "$patch" || fail "No GatherRead kernel change in $patch"
    if git -C "$kvaf" apply --reverse --check --include="$src" "$patch" 2>/dev/null; then
        echo "GatherRead progress deadline already applied"
    else
        git -C "$kvaf" apply --check --include="$src" "$patch" ||
            fail "Incompatible GatherRead SDK and KVIP patch. Check the local sources."
        git -C "$kvaf" apply --include="$src" "$patch"
        printf 'Applied GatherRead progress deadline. Reverse with git -C %q apply -R --include=%q %q\n' "$kvaf" "$src" "$patch"
    fi
    grep -Fq 'struct CpuProgressDeadline' "$kvaf/$src" || fail "Missing GatherRead progress deadline in $src"
}

# Preserve the actual installed package, which can differ from build-npu.
backup_gather_package() {
    local installed="$gather_cann/opp/vendors/cust/op_impl/aicpu"
    local archive="$installed/kernel/kvaf-aicpu-urma.tar.gz" json="$installed/config/kvaf_aicpu_urma.json"
    local backup
    [[ -f "$archive" && -f "$json" ]] || return 0
    mkdir -p "$build"
    backup=$(mktemp -d "$build/gather-backup.XXXXXXXX")
    cp -p "$archive" "$backup/"
    cp -p "$json" "$backup/kernel.json"
    printf 'Previous AICPU package saved. Restore with bash %q --install %q %q\n' "$gather_installer" "$backup" "$gather_cann"
}

# KVIP's resource and lease patches touch the same dispatcher. Stage both
# against the user's current files before applying a single checked diff.
prepare_local_lifetch() (
    local patches="$kvip/scripts/patches"
    local direct=access_operator/algorithms/get/direct/urma_aiv
    local header="$direct/include/kvaf_batch_get_device.h"
    local binding=bindings/src/npu_python_runtime.cc
    local session=runtime/include/session_access_operator.h
    local host_files=(
        access_operator/include/access_operator.h
        access_operator/include/ubmem/access_operator.h
        access_operator/providers/ubmem_aiv/access_operator.cc
        access_operator/providers/urma_aiv/access_operator.cc
        "$binding" "$session"
        runtime/execution/execution_dispatcher.cc
        runtime/include/execution_dispatcher.h
        runtime/include/runtime.h
    )
    local tmp before backup
    if [[ -e "$kvaf/$header" ]]; then
        grep -Fq 'KvafBatchGetDevice(' "$kvaf/$header" || fail "Incompatible LIFetch header: $kvaf/$header"
        if grep -Fq '"get_graph_urma_resources"' "$kvaf/$binding" &&
           grep -Fq 'GetPreparedGraphUrmaResources(' "$kvaf/$session"; then
            return 0
        fi
    fi
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    git -C "$tmp" init -q
    git -C "$tmp" --work-tree="$kvaf" add -f -- "${host_files[@]}"
    if [[ ! -f "$kvaf/$header" ]]; then
        git -C "$tmp" --work-tree="$kvaf" add -f -- "$direct/kernel/execute_batch_get_aiv.asc"
    fi
    before=$(git -C "$tmp" write-tree)
    if ! grep -Fq '"get_graph_urma_resources"' "$kvaf/$binding"; then
        git -C "$tmp" apply --cached "$patches/kvaf-main-fused-resources.patch"
    fi
    if ! grep -Fq 'GetPreparedGraphUrmaResources(' "$kvaf/$session"; then
        git -C "$tmp" apply --cached "$patches/kvaf-prepared-get-lease.patch"
    fi
    if [[ ! -f "$kvaf/$header" ]]; then
        # Extract only KVIP's include file. Never replace the SDK kernel or its build rules.
        git -C "$tmp" apply --cached --include="$header" "$patches/kvaf-main-fused-device.patch"
    fi
    git -C "$tmp" diff --cached --no-ext-diff --no-renames "$before" -- "${host_files[@]}" "$header" > "$tmp/changes.patch"
    [[ -s "$tmp/changes.patch" ]] || fail "KVIP patches did not provide the missing LIFetch interfaces"
    git -C "$kvaf" apply --check "$tmp/changes.patch"
    mkdir -p "$build"
    backup=$(mktemp "$build/lifetch-applied.XXXXXXXX.patch")
    cp "$tmp/changes.patch" "$backup"
    git -C "$kvaf" apply "$backup"
    printf 'Applied LIFetch SDK changes. Reverse with git -C %q apply -R %q\n' "$kvaf" "$backup"
)

if [[ "$with_gather_deadline" == true ]]; then
    gather_installer="$kvaf/access_operator/transports/aicpu_urma/package/install_kernel.sh"
    gather_artifact="$build/access_operator/transports/aicpu_urma"
    prepare_gather_deadline
fi

if [[ "$use_local_sources" == false ]]; then
    bash scripts/install_kvip.sh --main-kvaf "$legacy_kvip" "$kvaf" --source-only
elif [[ "$with_lifetch" == true ]]; then
    [[ -r "$kvip/python/kvip/adapters/vllm/lifetch_v2.py" ]] || fail "KVIP does not provide LIFetchV2: $kvip"
    prepare_local_lifetch
fi

if [[ "$mode" == --full ]]; then
    "$python_bin" -m pip install 'setuptools>=77.0.3,<81.0.0' 'setuptools-scm>=8' 'setuptools-rust>=1.9.0' 'pybind11>=2.13'
    if [[ -n "$vllm_source" ]]; then
        VLLM_TARGET_DEVICE=empty "$python_bin" -m pip install --no-deps --no-build-isolation -e "$vllm_source"
    fi
    "$python_bin" -c 'import vllm'
    "$python_bin" -m pip install --no-deps --no-build-isolation -e "$root"
fi

if [[ "$local_rebuild" == true ]]; then
    if [[ "$with_lifetch" == true ]]; then
        cmake --build "$build" --target kvaf_python_package --parallel "$jobs"
    fi
    if [[ "$with_gather_deadline" == true ]]; then
        cmake --build "$build" --target kvaf_aicpu_urma_kernel --parallel "$jobs"
    fi
elif [[ "$with_decode_kernels" == true ]]; then
    export BOOST_INCLUDEDIR="$include"
    export CMAKE_INCLUDE_PATH="$include${CMAKE_INCLUDE_PATH:+:$CMAKE_INCLUDE_PATH}"
    # The SDK's NPU build also installs its matching AICPU device kernels.
    if [[ "$with_gather_deadline" == true ]]; then
        backup_gather_package
    fi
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
if [[ "$with_lifetch" == true ]]; then
    (
        # Match the D launcher's import order, including the selected native extension.
        # shellcheck source=/dev/null
        source "$kvip/scripts/env.sh"
        export PYTHONPATH="$build/python${PYTHONPATH:+:$PYTHONPATH}"
        "$python_bin" - "$build" "$kvip" <<'PY'
import sys
from pathlib import Path

import kvaf
from kvip.adapters.vllm import lifetch_v2
from kvip.runtime.build import kvaf_build_paths

build, kvip = map(Path, sys.argv[1:])
for module, root in ((kvaf._kvaf, build), (lifetch_v2, kvip)):
    if not Path(module.__file__).resolve().is_relative_to(root / "python"):
        sys.exit(f"Unexpected import from {module.__file__}, expected {root}/python")
for owner, names in (
    (kvaf.NpuRuntime, ("begin_get_graph", "get_graph_urma_resources", "end_get_graph")),
    (lifetch_v2, ("V2Workspace", "bind_v2_selectors")),
):
    for name in names:
        if not callable(getattr(owner, name, None)):
            sys.exit(f"Missing LIFetchV2 dependency {owner.__name__}.{name}")
cann, headers = kvaf_build_paths(build)
print("LIFETCH_V2_BINDING_OK", kvaf._kvaf.__file__, headers, cann)
PY
    )
fi
if [[ "$mode" == --full ]]; then
    "$python_bin" -c 'import vllm, kvaf
from vllm_ascend.distributed.kv_transfer.kvaf.pd.connector import PDKVoffloadConnector
print("PD_SOURCE_INSTALL_OK", vllm.__version__, kvaf.__file__)'
fi
if [[ "$with_gather_deadline" == true ]]; then
    # Incremental CMake targets produce the package but do not install it.
    gather_so=aicpu_kernels_device/libkvaf_aicpu_urma.so
    tar -xOf "$gather_artifact/kvaf-aicpu-urma.tar.gz" "$gather_so" | cmp - "$gather_artifact/$gather_so" ||
        fail "GatherRead device package does not match the compiled kernel"
    if [[ "$local_rebuild" == true ]] &&
        ! bash "$gather_installer" --check "$gather_cann" "$gather_artifact" >/dev/null 2>&1; then
        backup_gather_package
        bash "$gather_installer" --install "$gather_artifact" "$gather_cann"
    fi
    bash "$gather_installer" --check "$gather_cann" "$gather_artifact"
    sha256sum "$gather_artifact/$gather_so"
    echo "GATHER_PROGRESS_DEADLINE_OK"
fi
printf 'KVAF_PD_BUILD_DIR=%s\nKVAF_PD_KVIP_ROOT=%s\n' "$build" "$kvip"
if [[ -n "$start_d" ]]; then
    if [[ "$with_lifetch" == true ]]; then
        render_lifetch_launcher() {
            sed -E -e "s/$backend_var/\\1li_fetch\\3/" -e "s/$backend_json/\\1\"li_fetch\"/" "$start_d"
        }
        if ! render_lifetch_launcher | cmp -s - "$start_d"; then
            launch_copy="${start_d%.sh}_lifetch.sh"
            if [[ -e "$launch_copy" ]]; then
                render_lifetch_launcher | cmp -s - "$launch_copy" || fail "Refusing to overwrite $launch_copy"
            else
                (umask 077; set -C; render_lifetch_launcher > "$launch_copy")
            fi
            bash -n "$launch_copy"
            start_d="$launch_copy"
        fi
    fi
    export KVAF_PD_BUILD_DIR="$build" KVAF_PD_KVIP_ROOT="$kvip" KVAF_PD_PYTHON="$python_bin"
    printf 'Starting D with %s\n' "$start_d"
    exec bash "$start_d"
fi
