#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compatibility entry: KVIP now owns preparation/build of the shared KVAF dependency.
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--fused-context" && "$1" != "--dual-runtime" ) ]]; then
    echo "Usage: bash scripts/install_kvaf.sh [--fused-context|--dual-runtime]" >&2
    exit 2
fi
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == --dual-runtime ]]; then
    exec bash "$repo_dir/scripts/install_kvaf_dual_runtime.sh"
fi
exec bash "$repo_dir/scripts/install_kvip.sh"
