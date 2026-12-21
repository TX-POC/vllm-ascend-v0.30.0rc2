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

# CANN（优先 $ASCEND_HOME_PATH；9.2.1 / 9.3.0 均可）
CANN=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
if [ ! -x "$CANN/tools/hcc/bin/aarch64-target-linux-gnu-g++" ]; then
  for c in /usr/local/Ascend/cann-9.2.1 /usr/local/Ascend/cann-9.3.0; do
    if [ -x "$c/tools/hcc/bin/aarch64-target-linux-gnu-g++" ]; then CANN="$c"; break; fi
  done
fi
HCC="$CANN/tools/hcc"
export ASCEND_HOME_PATH="$CANN"
# 编译器优先级：显式 CC/CXX > openEuler gcc-toolset-14 > CANN hcc > 系统默认 g++。
# CANN hcc 的 aarch64-target-linux-gnu-g++ sysroot 缺 elfutils/libdwfl.h，
# deep-jit 编不过（cann-9.2.1 / 9.3.0 都复现），所以能用 gcc-toolset-14 就不用它。
if [ -z "${CXX:-}" ]; then
  for cand in /opt/openEuler/gcc-toolset-14/root/usr/bin /usr/bin; do
    if [ -x "$cand/g++" ] && [ -x "$cand/gcc" ]; then
      export CC="$cand/gcc"
      export CXX="$cand/g++"
      break
    fi
  done
fi
if [ -z "${CXX:-}" ] && [ -x "$HCC/bin/aarch64-target-linux-gnu-g++" ]; then
  export CC="$HCC/bin/aarch64-target-linux-gnu-gcc"
  export CXX="$HCC/bin/aarch64-target-linux-gnu-g++"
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

# 3) 编译
cd "$DG_REPO"
echo "[build] repo=$DG_REPO  CANN=$CANN  CXX=${CXX:-g++}"
python3 setup.py build_ext --inplace --force

# 3) 提示 .so 位置（跨机拷贝要拷实体文件，不要拷符号链接）
find . -name '_C*.so' -newermt '-10 minutes' -exec ls -l {} \; 2>/dev/null | head -5

echo "[build] done. 验证:"
echo "  PYTHONPATH=$DG_REPO:\$PYTHONPATH python3 -c 'import deep_gemm; print(deep_gemm.__file__)'"
