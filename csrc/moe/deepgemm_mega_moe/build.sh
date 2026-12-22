#!/bin/bash
# 用本目录 op_kernel/ 的源码覆盖上游 DeepGEMM-Ascend checkout 后编译。
#
# 用法:
#   bash build.sh <DG_REPO>
#   DG_REPO  上游 DeepGEMM-Ascend checkout（建议 pristine fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7）
# 一般不用直接调它：仓库根的 scripts/install_dg_megamoe.sh 会按固定提交 clone 下游 checkout
# 到 third_party/DeepGEMM-Ascend（含子模块）后调用本脚本。
#
# op_kernel/ 只放与上游有差异的文件（按 DeepGEMM 仓库相对路径摆放）；覆盖后同一份构建
# 同时含 fp8_fp4_mega_moe 与 fp4_fp4_mega_moe，运行时用 VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE 选。
#
# 编译器要求（本脚本自动选，不用手动配）：deep-jit 的头文件用了 C++20 <format> 和
# <elfutils/libdwfl.h>。镜像默认的 gcc 12 编不过 <format>；CANN hcc（GCC 14.3）可以，
# 但它的 sysroot 没有 elfutils 头，脚本会自动 dnf/yum 安装 elfutils-devel（失败时按
# SSL 证书错误回退为本次调用关 sslverify）。
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
DG_REPO=${1:-${DG_REPO:-}}
if [ -z "$DG_REPO" ]; then
  echo "Usage: bash $0 <DeepGEMM-Ascend checkout>" >&2
  exit 2
fi
[ -f "$DG_REPO/setup.py" ] || { echo "[build] $DG_REPO is not a DeepGEMM-Ascend checkout" >&2; exit 2; }

if git -C "$DG_REPO" rev-parse --git-dir >/dev/null 2>&1; then
  head=$(git -C "$DG_REPO" rev-parse --short HEAD 2>/dev/null || echo '?')
  [ "$head" = "fd5d22d" ] || echo "[build] warning: $DG_REPO HEAD=$head, expected upstream fd5d22d" >&2
fi

# CANN（优先 $ASCEND_HOME_PATH；9.2.0 / 9.2.1 / 9.3.0 均可）
CANN=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
if [ ! -x "$CANN/tools/hcc/bin/aarch64-target-linux-gnu-g++" ]; then
  for c in /usr/local/Ascend/cann-9.2.1 /usr/local/Ascend/cann-9.3.0 /usr/local/Ascend/cann-9.2.0; do
    if [ -x "$c/tools/hcc/bin/aarch64-target-linux-gnu-g++" ]; then CANN="$c"; break; fi
  done
fi
HCC="$CANN/tools/hcc"
export ASCEND_HOME_PATH="$CANN"

# ---- 编译器选择 ----
probe_compiler() {
  local cxx="$1"; shift
  [ -x "$cxx" ] || return 1
  local tmp
  tmp=$(mktemp -d)
  printf '#include <format>\n#include <elfutils/libdwfl.h>\nint main(){return (int)std::format("{}", 1).size();}\n' > "$tmp/p.cpp"
  if "$cxx" -std=c++20 "$@" "$tmp/p.cpp" -o "$tmp/p" >/dev/null 2>&1; then
    rm -rf "$tmp"; return 0
  fi
  rm -rf "$tmp"; return 1
}

find_elfutils_include() {
  local d
  for d in /usr/include /usr/local/include; do
    if [ -f "$d/elfutils/libdwfl.h" ]; then echo "$d"; return 0; fi
  done
  return 1
}

install_elfutils_devel() {
  [ "$(id -u)" = 0 ] || return 1
  local pkg_cmd="" log_file
  if command -v dnf >/dev/null 2>&1; then pkg_cmd=dnf
  elif command -v yum >/dev/null 2>&1; then pkg_cmd=yum
  else return 1; fi
  echo "[build] installing elfutils headers ($pkg_cmd install -y elfutils-devel)" >&2
  log_file=$(mktemp)
  if "$pkg_cmd" install -y elfutils-devel >"$log_file" 2>&1; then rm -f "$log_file"; return 0; fi
  if grep -Eqi 'curl error \(60\)|SSL certificate problem|certificate verify failed' "$log_file"; then
    echo "[build] retrying elfutils-devel install with TLS verification off for this invocation" >&2
    if "$pkg_cmd" --setopt="*.sslverify=0" --setopt=gpgcheck=1 install -y elfutils-devel >"$log_file" 2>&1; then
      rm -f "$log_file"; return 0
    fi
  fi
  tail -20 "$log_file" >&2
  rm -f "$log_file"
  return 1
}

# 优先级：显式 CC/CXX > gcc-toolset-14 > CANN hcc（+elfutils 头）> 系统 g++
if [ -z "${CXX:-}" ]; then
  for cand in /opt/openEuler/gcc-toolset-14/root/usr/bin/g++ /usr/bin/g++; do
    if probe_compiler "$cand"; then
      export CC="${cand%g++}gcc" CXX="$cand"
      break
    fi
  done
fi
if [ -z "${CXX:-}" ] && [ -x "$HCC/bin/aarch64-target-linux-gnu-g++" ]; then
  hcc_cxx="$HCC/bin/aarch64-target-linux-gnu-g++"
  inc=""
  if ! inc=$(find_elfutils_include); then
    inc=""
    install_elfutils_devel || true
    inc=$(find_elfutils_include || true)
  fi
  if [ -n "$inc" ] && probe_compiler "$hcc_cxx" -I"$inc"; then
    export CC="$HCC/bin/aarch64-target-linux-gnu-gcc" CXX="$hcc_cxx"
    export CFLAGS="${CFLAGS:+$CFLAGS }-I$inc"
    export CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }-I$inc"
  fi
fi
if [ -z "${CXX:-}" ]; then
  echo "[build] error: no C++ compiler can build C++20 <format> + elfutils headers." >&2
  echo "[build]        need gcc >= 13 (gcc-toolset-14) or CANN hcc with elfutils-devel; or set CC/CXX." >&2
  exit 2
fi

export DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR:-$HOME/.dg_jit_cache}
export DG_USE_LOCAL_VERSION=0
export MAX_JOBS=${MAX_JOBS:-8}

# 1) 子模块（deep-jit / magic_enum 头文件）；已初始化时是空操作
if [ -f "$DG_REPO/.gitmodules" ] && [ ! -f "$DG_REPO/third-party/deep-jit/include/deep_jit/python_api.hpp" ]; then
  if git -C "$DG_REPO" rev-parse --git-dir >/dev/null 2>&1; then
    echo "[build] initialising DeepGEMM-Ascend submodules"
    git -C "$DG_REPO" submodule update --init --recursive
  fi
fi

# 2) 覆盖源码
echo "[build] overlay $(find "$HERE/op_kernel" -type f | wc -l) files -> $DG_REPO"
cp -a "$HERE/op_kernel/." "$DG_REPO/"

# 2.5) bisheng × 镜像 libstdc++ 兼容头 ---------------------------------------
# DeepGEMM 的 Ascend kernel 在运行时由 CANN 自带 bisheng（clang 15）JIT 编译，
# 用镜像里的 libstdc++ 头。openEuler gcc-12 新版 bits/stl_pair.h 删掉了
#   #if !defined(__clang__) || __clang_major__ >= 16
#   pair& operator=(const pair&) = delete;
#   #endif
# 这层保护，bisheng 15.0.5 会报 "class member cannot be redeclared"。这里不改
# 系统头/镜像，而是按当前镜像现场派生一份带保护的兼容副本；vllm 侧
# (vllm_ascend/ops/fused_moe/dg_mega_moe.py) 在启用 DG MegaMoe 时把它前置到
# CPATH，仅供 bisheng 子进程使用（该保护在 gcc 下恒真，对 gcc 语义等价）。
REPO_DIR="${REPO_DIR:-$(cd "$HERE/../../.." && pwd)}"
COMPAT_INCLUDE="$REPO_DIR/third_party/deepgemm_build_deps/bisheng_compat_include"
prepare_bisheng_compat() {
  local hdr src=""
  for hdr in /usr/include/c++/*/bits/stl_pair.h; do
    [ -f "$hdr" ] || continue
    if grep -q 'pair& operator=(const pair&) = delete;' "$hdr" \
       && ! grep -q '__clang_major__' "$hdr"; then
      src="$hdr"
      break
    fi
  done
  if [ -z "$src" ]; then
    echo "[build] bisheng/libstdc++ compat: system bits/stl_pair.h already has the clang guard; nothing to do"
    return 0
  fi
  mkdir -p "$COMPAT_INCLUDE/bits"
  python3 - "$src" "$COMPAT_INCLUDE/bits/stl_pair.h" <<'PY_COMPAT'
import sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
text = src.read_text()
marker = "      pair& operator=(const pair&) = delete;\n"
if marker not in text:
    sys.exit(f"compat: assignment-delete line not found in {src}")
dst.write_text(text.replace(
    marker,
    "#if !defined(__clang__) || __clang_major__ >= 16\n" + marker + "#endif\n"))
PY_COMPAT
  echo "[build] bisheng/libstdc++ compat header -> $COMPAT_INCLUDE/bits/stl_pair.h (derived from $src)"
  echo "[build] (vllm puts it on CPATH when VLLM_ASCEND_ENABLE_DG_MEGAMOE=1)"
}
prepare_bisheng_compat

# 3) 编译
cd "$DG_REPO"
echo "[build] repo=$DG_REPO  CANN=$CANN"
echo "[build] CXX=$CXX ($("$CXX" --version 2>/dev/null | head -1))"
python3 setup.py build_ext --inplace --force

# 4) 提示 .so 位置（跨机拷贝要拷实体文件，不要拷符号链接）
find . -name '_C*.so' -newermt '-10 minutes' -exec ls -l {} \; 2>/dev/null | head -5

echo "[build] done. 验证:"
echo "  PYTHONPATH=$DG_REPO:\$PYTHONPATH python3 -c 'import deep_gemm; print(deep_gemm.__file__)'"
