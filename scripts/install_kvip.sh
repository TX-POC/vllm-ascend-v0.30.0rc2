#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Install the external operators; never copy their source into vLLM.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
kvip_dir="$repo_dir/third_party/KVIP"
kvip_branch=main
kvip_revision=9c08e2842feb97b0672b309b37a34521daae4cd7
kvaf_branch=main
kvaf_revision=54b5fd0b4703ed849467f357cfaca9f499236798
source_only=false
build_args=(--with-aicpu)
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
        --transport=urma|--transport=ubmem) ;; # Accepted for compatibility; build the URMA fused operator.
        --skip-kvaf-build) build_args+=("$1") ;;
        --help|-h)
            echo "Usage: bash scripts/install_kvip.sh [--source-only] [--skip-kvaf-build]"
            echo "       bash scripts/install_kvip.sh --main-kvaf KVIP_CHECKOUT KVAF_CHECKOUT [--source-only] [--skip-kvaf-build]"
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
if [[ "$source_only" == false ]]; then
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
            branch="$kvip_branch"
            revision="$kvip_revision"
        else
            directory="$kvaf_dir"
            branch="$kvaf_branch"
            revision="$kvaf_revision"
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
        git clone --no-checkout --branch "$branch" "https://gitcode.com/CacheOS/$dependency.git" "$directory"
        git -C "$directory" checkout --detach "$revision"
        echo "$dependency source ready: $directory @ $revision"
        if [[ "$dependency" == KVAF ]]; then
            build_args=(--with-aicpu)
        fi
    done
fi
if [[ "$source_only" == true ]]; then
    exec bash "$kvip_dir/scripts/build.sh" --prepare-only --kvaf-root "$kvaf_dir" --transport urma
fi
bash "$kvip_dir/scripts/build.sh" --kvaf-root "$kvaf_dir" --transport urma ${build_args[@]+"${build_args[@]}"}
PYTHONPATH="$kvip_dir/python${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON:-python3}" - "$kvaf_dir/build-npu" <<'PYBUILD'
import sys
from pathlib import Path
from kvip.runtime.build import build_libraries, kvaf_build_paths

build_dir = Path(sys.argv[1])
cann, headers = kvaf_build_paths(build_dir)
for operator in ("lifetch", "lifetchv2"):
    paths = build_libraries(
        cache_dir=build_dir / "lifetch", cann=cann, headers=headers,
        soc="Ascend950PR_9599", operator=operator,
    )
    print(f"URMA {operator} ready: {paths}", flush=True)
PYBUILD
echo "KVIP ready for URMA LIFetchV2 and KVAF BatchGet. Source $kvip_dir/scripts/env.sh before standalone checks."
