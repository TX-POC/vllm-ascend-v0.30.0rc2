#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Install the external operators; never copy their source into vLLM.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
kvip_dir="$repo_dir/third_party/KVIP"
# shellcheck source=scripts/kvaf_dependency_versions.sh
source "$repo_dir/scripts/kvaf_dependency_versions.sh"
legacy_pd=false
pd_build=false
source_only=false
build_args=(--with-aicpu)
skip_kvaf_build=false
main_kvip_dir=""
main_kvaf_dir=""
while (( $# )); do
    case "$1" in
        --source-only) source_only=true ;;
        --main-kvaf)
            if (( $# < 3 )) || [[ ! -d "$2" || ! -d "$3" ]]; then
                echo "--main-kvaf requires existing KVIP and KVAF checkout directories" >&2
                exit 2
            fi
            main_kvip_dir="$(cd "$2" && pwd)"
            main_kvaf_dir="$(cd "$3" && pwd)"
            shift 2 ;;

        --transport)
            case "${2:-}" in
                urma|ubmem) shift ;;
                *) echo "--transport requires urma or ubmem" >&2; exit 2 ;;
            esac ;;
        --transport=urma|--transport=ubmem) ;; # Accepted for compatibility; this installer selects URMA.
        --skip-kvaf-build) skip_kvaf_build=true; build_args+=("$1") ;;
        --help|-h)
            echo "Usage: bash scripts/install_kvip.sh [--source-only] [--skip-kvaf-build]"
            echo "       bash scripts/install_kvip.sh --main-kvaf KVIP_CHECKOUT KVAF_CHECKOUT [--source-only] [--skip-kvaf-build]"
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
if [[ -n "$main_kvaf_dir" ]]; then
    actual_kvip=$(git -C "$main_kvip_dir" rev-parse HEAD)
    actual_kvaf=$(git -C "$main_kvaf_dir" rev-parse HEAD)
    if [[ "$actual_kvip" == "$kvip_revision" && "$actual_kvaf" == "$kvaf_revision" ]]; then
        pd_build=true
        if [[ "$source_only" == true ]]; then
            echo "PD sources ready: KVIP $actual_kvip / KVAF $actual_kvaf"
            exit 0
        fi
        if [[ "$skip_kvaf_build" == false ]]; then
            export KVAF_PD_SDK_ROOT="$main_kvaf_dir" KVAF_PD_KVIP_ROOT="$main_kvip_dir"
            export KVAF_PD_PYTHON=${KVAF_PD_PYTHON:-${PYTHON:-python3}}
            exec bash "$repo_dir/scripts/build_kvaf_pd_a.sh" --sdk-only --with-decode-kernels
        fi
    elif [[ "$actual_kvip" == "$legacy_kvip_revision" && "$actual_kvaf" == "$legacy_kvaf_revision" ]]; then
        legacy_pd=true
    elif [[ "$actual_kvip" != "$kvip_release_revision" || "$actual_kvaf" != "$kvaf_release_revision" ]]; then
        echo "Expected release KVIP $kvip_release_revision / KVAF $kvaf_release_revision, or PD KVIP $kvip_revision / KVAF $kvaf_revision" >&2
        exit 1
    fi
fi
if [[ "$source_only" == false && "$legacy_pd" == false && "$pd_build" == false ]]; then
    # KVAF's NPU build enables Pull providers that use Boost PropertyTree headers.
    boost_found=false
    for include_dir in "${BOOST_INCLUDEDIR:-}" "${BOOST_ROOT:-}" "${BOOST_ROOT:+$BOOST_ROOT/include}" /usr/include /usr/local/include; do
        if [[ -n "$include_dir" && -f "$include_dir/boost/property_tree/json_parser.hpp" ]]; then
            boost_found=true
            break
        fi
    done
    if [[ "$boost_found" == false ]]; then
        if command -v yum >/dev/null && [[ "$EUID" == 0 ]]; then
            yum_log="$(mktemp)"
            if yum install -y boost-devel >"$yum_log" 2>&1; then
                cat "$yum_log"
                rm -f "$yum_log"
            else
                cat "$yum_log" >&2
                if ! grep -Eqi 'curl error \(60\)|SSL certificate problem|certificate verify failed' "$yum_log"; then
                    rm -f "$yum_log"
                    exit 1
                fi
                rm -f "$yum_log"
                echo "Retrying Boost installation without TLS certificate verification for this yum invocation. RPM signature checking remains enabled." >&2
                yum --setopt=sslverify=false --setopt=gpgcheck=1 install -y boost-devel
            fi
        elif command -v apt-get >/dev/null && [[ "$EUID" == 0 ]]; then
            apt-get install -y libboost-dev
        else
            echo "KVAF NPU build requires Boost headers. Install boost-devel (yum) or libboost-dev (apt), or set BOOST_INCLUDEDIR." >&2
            exit 1
        fi
    fi
fi
if [[ -n "$main_kvaf_dir" ]]; then
    kvip_dir="$main_kvip_dir"
    kvaf_dir="$main_kvaf_dir"
else
    kvaf_dir="$repo_dir/third_party/KVAF"
    for dependency in KVIP KVAF; do
        if [[ "$dependency" == KVIP ]]; then
            directory="$kvip_dir"
            revision="$kvip_release_revision"
        else
            directory="$kvaf_dir"
            revision="$kvaf_release_revision"
        fi
        if [[ -d "$directory/.git" || -f "$directory/.git" ]] &&
           [[ "$(git -C "$directory" rev-parse HEAD)" == "$revision" ]]; then
            echo "$dependency source ready: $directory @ $revision"
            continue
        fi
        if [[ -e "$directory" || -L "$directory" ]]; then
            backup="$(mktemp -d "$repo_dir/third_party/$dependency-backup.XXXXXX")"
            mv "$directory" "$backup/$dependency"
            echo "Previous $dependency preserved: $backup/$dependency"
        fi
        git clone --no-checkout --branch main "https://gitcode.com/CacheOS/$dependency.git" "$directory"
        git -C "$directory" checkout --detach "$revision"
        echo "$dependency source ready: $directory @ $revision"
        if [[ "$dependency" == KVAF ]]; then
            build_args=(--with-aicpu)
        fi
    done
fi
if [[ "$legacy_pd" == true ]]; then
    # The legacy PD recipe builds only AIV by default. Keep --skip-kvaf-build
    # when the caller already built the exact, checked PD SDK.
    build_args=("${build_args[@]:1}")
    # Keep the pinned KVIP build recipe and its AIV Direct Get patch aligned with KVAF main.
    compat_patch="$repo_dir/scripts/patches/kvip-kvaf-95a14f1.patch"
    revision_patch="$repo_dir/scripts/patches/kvip-kvaf-parallel-revision.patch"
    if ! git -C "$kvip_dir" apply --unidiff-zero --reverse --check "$revision_patch" 2>/dev/null; then
        if ! git -C "$kvip_dir" apply --reverse --check "$compat_patch" 2>/dev/null; then
            git -C "$kvip_dir" apply "$compat_patch"
        fi
        git -C "$kvip_dir" apply --unidiff-zero "$revision_patch"
    fi
fi
if [[ "$source_only" == true ]]; then
    transport=urma
    if [[ "$legacy_pd" == true ]]; then transport=ubmem; fi
    exec bash "$kvip_dir/scripts/build.sh" --prepare-only --kvaf-root "$kvaf_dir" --transport "$transport"
fi
if [[ "$pd_build" == true ]]; then
    # KVIP's top-level builder pins the colocated SDK. The PD pair was checked
    # above. Reuse its native LIDU and URMA builders with the PD build tree.
    "${PYTHON:-python3}" - "$kvip_dir" "$kvaf_dir" "$kvaf_revision" "${KVAF_PD_BUILD_JOBS:-2}" <<'PYBUILD'
import json
import os
import runpy
import sys
from pathlib import Path

kvip, sdk = map(Path, sys.argv[1:3])
jobs = int(sys.argv[4])
if jobs < 1:
    raise ValueError("KVAF_PD_BUILD_JOBS must be positive")
build = sdk / "build-npu"
recipe = runpy.run_path(str(kvip / "scripts/build.py"))
sys.path[:0] = [str(build / "python"), str(kvip / "python")]
recipe["runtime_preflight"]()
import kvaf

if not Path(kvaf._kvaf.__file__).resolve().is_relative_to(build / "python"):
    raise RuntimeError(f"Expected KVAF extension under {build}")
for binding in ("get_graph_urma_resources", "get_execution_resources", "check_batch_get_status",
                "prepare_parallel_cpu_pull"):
    getattr(kvaf.NpuRuntime, binding)
for name in ("execute_batch_get", "execute_batch_put", "execute_batch_get_raw_addr",
             "gather_batch_get", "scatter_batch_get"):
    kernel = build / "bin" / f"kvaf_{name}_kernels.o"
    if not kernel.is_file():
        raise FileNotFoundError(kernel)
soc = recipe["lifetch_soc"]()
env = dict(os.environ, PYTHON=sys.executable, SOC_VERSION=soc,
           NANOVLLM_A5_OPS_BUILD_JOBS=str(jobs), NANOVLLM_A5_OPS_PYTHON=sys.executable)
recipe["build_lidu"](env)
recipe["call"]([sys.executable, "-m", "pip", "install", "--no-build-isolation", "-e", kvip])
recipe["build_urma_bridges"](build, soc, jobs)
state = dict(kvaf=str(sdk), revision=sys.argv[3], transport="urma", kvaf_build_dir=str(build))
manifest = kvip / "build/dependencies.json"
manifest.parent.mkdir(exist_ok=True)
manifest.write_text(json.dumps(state, indent=2))
PYBUILD
    echo "PD KVIP ready for URMA. Source $kvip_dir/scripts/env.sh before standalone checks."
    exit 0
fi
if [[ "$legacy_pd" == false ]]; then
    bash "$kvip_dir/scripts/build.sh" --kvaf-root "$kvaf_dir" --transport urma ${build_args[@]+"${build_args[@]}"}
    echo "KVIP ready for URMA. Source $kvip_dir/scripts/env.sh before standalone checks."
    exit 0
fi
cann_args=()
if [[ -n "${ASCEND_CANN_PACKAGE_PATH:-}" ]]; then
    cann_args=(--cann "$ASCEND_CANN_PACKAGE_PATH")
fi
bash "$kvip_dir/scripts/build.sh" --kvaf-root "$kvaf_dir" --transport ubmem "${cann_args[@]}" "${build_args[@]}"
PYTHONPATH="$kvip_dir/python${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON:-python3}" - "$kvaf_dir/build-npu" <<'PYBUILD'
import sys
from pathlib import Path
from kvip.runtime.build import build_libraries, kvaf_build_paths

build_dir = Path(sys.argv[1])
cann, headers = kvaf_build_paths(build_dir)
paths = build_libraries(cache_dir=build_dir / "lifetch", cann=cann, headers=headers, soc="Ascend950PR_9599")
print(f"URMA LIFetch ready: {paths}", flush=True)
PYBUILD
echo "KVIP ready for URMA and UBmem. Source $kvip_dir/scripts/env.sh before standalone checks."
