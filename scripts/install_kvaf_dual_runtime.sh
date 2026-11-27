#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the pinned SDK with KVIP's existing AIV capacity fix, without LIFetch.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sdk="$repo_dir/third_party/KVAF"
kvip="$repo_dir/third_party/KVIP"
sdk_revision=813f1750a50b7e6c92d5f5397f2fbc05befef6da
kvip_revision=d6cfd392f722dd3f96ef6e05175f503aac511dbb
capacity_patch="$kvip/scripts/patches/kvaf-aiv-direct-get-capacity.patch"

has_only_capacity_patch() (
    # Compare against an isolated index containing the base's exact patch.
    # Never reverse a patch in the working tree or change the user's index.
    local index_dir
    [[ -z "$(git -C "$sdk" ls-files --others --exclude-standard)" ]] || exit 1
    git -C "$sdk" diff --cached --quiet || exit 1
    index_dir="$(mktemp -d)"
    trap 'rm -f -- "$index_dir/index" "$index_dir/index.lock"; rmdir -- "$index_dir"' EXIT
    GIT_INDEX_FILE="$index_dir/index" git -C "$sdk" read-tree HEAD &&
        GIT_INDEX_FILE="$index_dir/index" git -C "$sdk" apply --cached "$capacity_patch" &&
        GIT_INDEX_FILE="$index_dir/index" git -C "$sdk" diff --quiet
)

prepare_official_source() {
    local directory="$1" url="$2" revision="$3" backup
    # Preserve legacy KVIP patches and compiled outputs before replacing a checkout.
    if [[ -e "$directory" || -L "$directory" ]] && {
        [[ -L "$directory" ]] ||
        [[ "$(git -C "$directory" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]] ||
        { [[ -n "$(git -C "$directory" status --porcelain)" ]] &&
            ! { [[ "$directory" == "$sdk" ]] && has_only_capacity_patch; }; }
    }; then
        backup="$(mktemp -d "${directory}-backup.XXXXXX")"
        mv -- "$directory" "$backup/$(basename "$directory")"
        echo "Previous dependency preserved: $backup/$(basename "$directory")"
    fi
    if [[ ! -e "$directory" ]]; then
        git clone --no-checkout "$url" "$directory"
    fi
    if ! git -C "$directory" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$directory" fetch origin "$revision"
    fi
    git -C "$directory" checkout --detach "$revision"
}

python3 - <<'PY'
import sys
if sys.version_info < (3, 12):
    raise RuntimeError("KVIP requires the serving Python >= 3.12")
import torch
import torch_npu
PY
mkdir -p "$repo_dir/third_party"
prepare_official_source "$kvip" https://gitcode.com/CacheOS/KVIP.git "$kvip_revision"
prepare_official_source "$sdk" https://gitcode.com/CacheOS/KVAF.git "$sdk_revision"
# The base's KVIP build applies this fix: AIV Direct Get reads caller-owned
# descriptors, independently of the transport's 65536-request resource budget.
# Keep the same fix here; AICPU Get still uses the wrapper's bounded chunks.
if ! git -C "$sdk" apply --reverse --check "$capacity_patch" 2>/dev/null; then
    git -C "$sdk" apply --check "$capacity_patch"
    git -C "$sdk" apply "$capacity_patch"
fi
sdk_source_status="$(git -C "$sdk" status --porcelain)"
sdk_source_diff="$(git -C "$sdk" diff --binary HEAD)"
echo "KVIP AIV Direct Get capacity fix ready; AICPU capacity is unchanged."
# Keep the compiler compatibility override without further SDK source changes.
source "$sdk/scripts/cann_root.sh"
cann_root="$(kvaf_find_cann_root)"
aicpu_cxx="${KVAF_AICPU_CXX:-$cann_root/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++}"
aicpu_wrapper="$sdk/build-npu/kvaf-aicpu-cxx-with-cstdio"
if [[ ! -x "$aicpu_cxx" || "$aicpu_cxx" == "$aicpu_wrapper" ]]; then
    echo "Set KVAF_AICPU_CXX to the original executable AICPU compiler: $aicpu_cxx" >&2
    exit 1
fi
mkdir -p "$sdk/build-npu"
printf '#!/usr/bin/env bash\nexec %q -include cstdio "$@"\n' "$aicpu_cxx" > "$aicpu_wrapper"
chmod +x "$aicpu_wrapper"
echo "AICPU build compatibility: force-include cstdio; no additional SDK source changes."
bash "$sdk/build.sh" cpu
KVAF_AICPU_CXX="$aicpu_wrapper" bash "$sdk/build.sh" npu
bash "$sdk/build.sh" npu --check-kernel
# Build only LIDU from KVIP; its full build.py applies SDK patches.
bash "$kvip/csrc/operators/lidu/build_lidu_fused_batch_get_prepare_mtp.sh"
python3 -m pip install --no-deps --no-build-isolation -e "$kvip"
mkdir -p "$kvip/build"
python3 - "$sdk" "$kvip" "$sdk_revision" <<'PY'
import json
import sys
from pathlib import Path
sdk, kvip = map(Path, sys.argv[1:3])
state = dict(kvaf=str(sdk), revision=sys.argv[3], transport="urma", kvaf_build_dir=str(sdk / "build-npu"))
(kvip / "build/dependencies.json").write_text(json.dumps(state, indent=2))
PY
if [[ "$(git -C "$sdk" status --porcelain)" != "$sdk_source_status" ||
      "$(git -C "$sdk" diff --binary HEAD)" != "$sdk_source_diff" ||
      -n "$(git -C "$kvip" status --porcelain)" ]]; then
    echo "Build changed source files; inspect the external checkouts before serving." >&2
    exit 1
fi
echo "AIV/AICPU SDK with the base AIV capacity fix and KVIP LIDU ready."
echo "Restart vLLM. If the SDK revision changed, also use the matching CPU service."
echo "Source $kvip/scripts/env.sh. LIFetch is not built by this batch_get-only installer."
