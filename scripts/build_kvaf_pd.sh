#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# A5 + K5, PD 分离。仅编译安装，不停止或启动服务。
set -euo pipefail

usage() {
    cat <<'HELP'
用法
  bash scripts/build_kvaf_pd.sh p [--with-lmcache] [已有 P 启动脚本]
  bash scripts/build_kvaf_pd.sh d [已有 D 启动脚本]
  bash scripts/build_kvaf_pd.sh k

P/D 在已配置 CANN 和 ATB 的服务容器内运行。将安装 Python 包并更新 CANN AICPU 算子。
如传入启动脚本，将在原目录生成带版本号的副本，原文件保持不变。
--with-lmcache 仅在 P 端构建本地 DDR 前缀缓存依赖，需可见的 NPU。是否启用由启动配置控制。
离线时请另备 KVAF_PD_OUT 下的 LMCache、LMCache-Ascend 及其子模块，确认 hcomm 与 CANN 兼容。
K 在各台已安装 UMDK 的鲲鹏主机上运行，无需 vLLM、KVIP 或 CANN。
可设置 KVAF_PD_BASE、KVAF_PD_FRAMEWORK_ROOT、KVAF_PD_OUT、KVAF_PD_BUILD_JOBS。
可用 KVAF_URMA_INCLUDE_DIR 和 KVAF_URMA_LIBRARY 指定 K 的头文件目录和 liburma.so。
离线构建时请将对应 Git 检出放在 KVAF_PD_OUT 下的 KVAF 和 KVIP 目录。
HELP
}
fail() { printf '错误：%s\n' "$*" >&2; exit 1; }
role=${1:-}
case "$role" in
    p|d) ;;
    k) (( $# == 1 )) || { usage; exit 2; } ;;
    --help|-h) usage; exit 0 ;;
    *) usage; exit 2 ;;
esac
shift
with_lmcache=0
if [[ ${1:-} == --with-lmcache ]]; then
    [[ "$role" == p ]] || { usage; exit 2; }
    with_lmcache=1
    shift
fi
(( $# <= 1 )) || { usage; exit 2; }
fw_rev=6fdc05b0140ae508f3a5a6c861ab8cf03041f5f0
sdk_rev=5d3efdf3ff6fb9ab6a4d70164a92b3398cae51d2
kvip_rev=98e485a209d8329bdd626ac6b15143a782483f73
version=${fw_rev:0:9}
if [[ "$role" == k ]]; then
    base=${KVAF_PD_BASE:-$HOME}
else
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
    if [[ -f "$script_dir/build_kvaf_pd_a.sh" ]]; then
        framework=$(dirname "$script_dir")
    else
        # 也支持将入口脚本单独放在框架仓库的上级目录。
        framework=${KVAF_PD_BASE:-$script_dir}/vllm-ascend-v0.30.0rc2
    fi
    fw=$(realpath -m "${KVAF_PD_FRAMEWORK_ROOT:-$framework}")
    base=${KVAF_PD_BASE:-$(dirname "$fw")}
fi
out=$(realpath -m "${KVAF_PD_OUT:-$base/kvaf-pd-$version}")
sdk="$out/KVAF"
kvip="$out/KVIP"
export KVAF_PD_BUILD_JOBS=${KVAF_PD_BUILD_JOBS:-2}
[[ "$KVAF_PD_BUILD_JOBS" =~ ^[1-9][0-9]*$ ]] || fail 'KVAF_PD_BUILD_JOBS 应为正整数'
launcher=
if [[ -n ${1:-} ]]; then
    launcher=$(realpath -e -- "$1")
    [[ -f "$launcher" ]] || fail "未找到 $launcher"
    bash -n "$launcher"
fi
mkdir -p "$out/logs"
log=$(mktemp "$out/logs/$role-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
echo "编译日志 $log"
exec > >(tee -a "$log") 2>&1
trap 'printf "构建失败，退出码 %s，详见 %s\n" "$?" "$log" >&2' ERR
printf '角色 %s  版本 %s  构建目录 %s\n' "$role" "$version" "$out"

# 只对新目录检出指定提交。已有源码版本不一致或已修改时保留现场。
pinned_source() {
    local dir=$1 repo=$2 rev=$3
    if [[ ! -e "$dir" ]]; then
        git clone --no-checkout --single-branch --branch "${4:-main}" "$repo" "$dir"
        git -C "$dir" switch --detach "$rev"
    fi
    [[ -e "$dir/.git" && $(git -C "$dir" rev-parse HEAD) == "$rev" ]] ||
        fail "$dir 需要提交 $rev，请检查目录或设置新的 KVAF_PD_OUT"
    git -C "$dir" diff --quiet HEAD -- || fail "$dir 有本地修改，已保留。请检查或指定新的 KVAF_PD_OUT"
    printf '源码 %s  %s\n' "$dir" "$rev"
}

if [[ "$role" == k ]]; then
    pinned_source "$sdk" https://github.com/TX-POC/KVAF-Develop.git "$sdk_rev"
    kb="$sdk/build-hostcpu-k"
    inc=${KVAF_URMA_INCLUDE_DIR:-}
    lib=${KVAF_URMA_LIBRARY:-}
    if [[ -z "$inc" && -r /usr/include/ub/umdk/urma/urma_api.h ]]; then inc=/usr/include/ub/umdk/urma; fi
    if [[ -z "$lib" && -r /usr/lib64/liburma.so ]]; then lib=/usr/lib64/liburma.so; fi
    opts=()
    if [[ -n "$inc" ]]; then
        [[ -r "$inc/urma_api.h" ]] || fail "未找到 $inc/urma_api.h"
        opts+=("-DKVAF_URMA_INCLUDE_DIR=$inc")
    fi
    if [[ -n "$lib" ]]; then
        [[ -r "$lib" ]] || fail "未找到 $lib"
        opts+=("-DKVAF_URMA_LIBRARY=$lib")
    fi
    # 与框架 scripts/kvaf_pd_k.sh 的 CPU 服务配置一致，K 无需另行下载框架。
    cmake -S "$sdk" -B "$kb" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DKVAF_BUILD_REMOTE_CPU_SERVICE=ON -DKVAF_BUILD_PYTHON=OFF \
        -DKVAF_CPU_ENABLE_URMA=ON -DKVAF_ENABLE_NPU_PULL=OFF \
        -DKVAF_ENABLE_AICPU_URMA=OFF -DKVAF_ENABLE_AICPU_CPU_PUSH=OFF \
        -DKVAF_ENABLE_CPU_OFFLOAD=OFF -DKVAF_ENABLE_AIV_BATCH_GET=OFF \
        -DKVAF_ENABLE_AIV_BATCH_PUT=OFF -DBUILD_TESTING=OFF "${opts[@]}"
    cmake --build "$kb" --parallel "$KVAF_PD_BUILD_JOBS" --target kvaf_cpu_service
    bin="$kb/runtime/kvaf_cpu_service"
    [[ -x "$bin" ]] || fail "未生成 $bin"
    libs=$(ldd "$bin")
    printf '%s\n' "$libs"
    [[ "$libs" != *"not found"* ]] || fail '存在未找到的动态库，请检查 UMDK 和 LD_LIBRARY_PATH'
    printf 'K_BUILD_OK\nK 服务程序 %s\n' "$bin"
    exit 0
fi

[[ -f "$fw/scripts/build_kvaf_pd_a.sh" && -f "$fw/scripts/kvaf_dependency_versions.sh" ]] ||
    fail "找不到框架构建入口，请检查 KVAF_PD_FRAMEWORK_ROOT ($fw)"
# 允许包含集成基线的后续提交。浅克隆缺少历史时核对当前提交中的脚本。
if ! git -C "$fw" merge-base --is-ancestor "$fw_rev" HEAD 2>/dev/null; then
    if [[ $(git -C "$fw" rev-parse --is-shallow-repository) != true ]] ||
        ! git -C "$fw" show HEAD:scripts/build_kvaf_pd.sh 2>/dev/null | cmp -s - "${BASH_SOURCE[0]}"; then
        fail "请确认 $fw 的 v0.30.0rc2-develop 分支包含 $version。脚本不会改动框架分支。"
    fi
fi
cd "$fw"
source scripts/kvaf_dependency_versions.sh
[[ "$sdk_rev" == "$kvaf_revision" && "$kvip_rev" == "$kvip_revision" ]] || fail '框架依赖版本与预期不一致'
export KVAF_PD_PYTHON=${KVAF_PD_PYTHON:-/usr/local/python3.12.13/bin/python3}
KVAF_PD_PYTHON=$(command -v "$KVAF_PD_PYTHON") || fail '请用 KVAF_PD_PYTHON 指定服务容器内的 Python'
export ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0}}
export KVAF_PD_SDK_ROOT="$sdk" KVAF_PD_KVIP_ROOT="$kvip" KVAF_PD_BUILD_DIR="$sdk/build-npu"
[[ -r "$ASCEND_CANN_PACKAGE_PATH/include/acl/acl.h" ]] || fail "缺少 CANN 头文件，请检查 $ASCEND_CANN_PACKAGE_PATH"
pinned_source "$sdk" "$kvaf_repository" "$sdk_rev"
pinned_source "$kvip" "$kvip_repository" "$kvip_rev"
if (( with_lmcache )); then
    pinned_source "$out/LMCache" https://github.com/TX-POC/LMCache.git \
        a7934b7945f9a305a5cd1ff01e6f735a46ef5298 v0.4.5
    pinned_source "$out/LMCache-Ascend" https://github.com/TX-POC/LMCache-Ascend.git \
        bbcdf0e2f5df610e5bea94b5e3e5def933ea4d23 dsv4_support_045
    git -C "$out/LMCache-Ascend" submodule update --init --recursive
    git -C "$out/LMCache-Ascend" submodule status --recursive
fi
bash scripts/build_kvaf_pd_a.sh --full --with-decode-kernels --with-lifetch --with-gather-deadline

if (( with_lmcache )); then
    # 复用容器的 torch、torch_npu 及 vLLM，不引入 LMCache 上游的 CUDA 依赖。
    # 每次使用独立目录，导入验证成功后才在 env-p.sh 中引用。
    lmcache_site=$(mktemp -d "$out/lmcache-p-XXXXXX")
    env -u USE_MINDSPORE ASCEND_HOME_PATH="$ASCEND_CANN_PACKAGE_PATH" NO_CUDA_EXT=1 \
        "$KVAF_PD_PYTHON" - "$out" "$lmcache_site" <<'PY'
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile

out, site = map(Path, sys.argv[1:])
source = out / "LMCache-Ascend"
packages = ("aiofile", "caio", "aiofiles", "sortedcontainers")
missing = [name for name in packages if find_spec(name) is None]
# 保留 setuptools_scm 所需的 Git 信息。仅在临时副本中适配 SoC 名称和 PAC 掩码。
with tempfile.TemporaryDirectory(prefix="lmcache-build-", dir=out) as tmp:
    build = Path(tmp) / "LMCache-Ascend"
    clone = ["git", "clone", "-q", "--local", "--no-hardlinks"]
    subprocess.run([*clone, source, build], check=True)
    hcomm = build / "third_party/hcomm"
    hcomm.rmdir()
    hcomm.symlink_to(source / "third_party/hcomm", target_is_directory=True)
    # CANN 9.2 的 CompareScalar 和 Select 共用 uint8_t 掩码，不能通过软链接改写原始子模块。
    ops = build / "third_party/kvcache-ops"
    subprocess.run([*clone, source / "third_party/kvcache-ops", ops], check=True)
    patches = Path("scripts/patches").resolve()
    subprocess.run(["git", "-C", build, "apply", patches / "lmcache-ascend-soc-case.patch"], check=True)
    subprocess.run(["git", "-C", ops, "apply", patches / "kvcache-ops-pac-mask.patch"], check=True)
    print("LMCache-Ascend PAC mask: uint8_t (temporary build)", flush=True)
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation",
        "--target", site, out / "LMCache", build, *missing,
    ], check=True)
PY
    PYTHONPATH="$lmcache_site:$sdk/build-npu/python${PYTHONPATH:+:$PYTHONPATH}" \
        "$KVAF_PD_PYTHON" - "$lmcache_site" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

try:
    import torch_npu
    import vllm
    import lmcache_ascend
    import lmcache
    from lmcache_ascend import c_ops
    from lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1 import LMCacheAscendConnectorV1Dynamic
except ImportError as exc:
    raise SystemExit(f"LMCache 导入失败，请检查容器依赖及 CANN 环境：{exc}") from exc

for module in (lmcache, lmcache_ascend, c_ops):
    if not Path(module.__file__).resolve().is_relative_to(sys.argv[1]):
        raise SystemExit(f"加载了其他版本的 {module.__name__}：{module.__file__}")
if version("lmcache") != "0.4.5" or lmcache.torch_device_type != "npu":
    raise SystemExit("需要 LMCache 0.4.5 和 Ascend NPU 后端")
print("LMCACHE_P_BUILD_OK", LMCacheAscendConnectorV1Dynamic.__name__, c_ops.__file__)
PY
fi

# 生成用于后续启动的环境文件。编译与启动分开，不改变模型或服务参数。
env_file="$out/env-$role.sh"
{
    printf 'export KVAF_PD_PYTHON=%q\n' "$KVAF_PD_PYTHON"
    printf 'export KVAF_PD_SDK_ROOT=%q\n' "$sdk"
    printf 'export KVAF_PD_BUILD_DIR=%q\n' "$sdk/build-npu"
    printf 'export KVAF_PD_KVIP_ROOT=%q\n' "$kvip"
    if (( with_lmcache )); then
        printf 'export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' "$lmcache_site"
    fi
} > "$env_file"
if [[ -n "$launcher" ]]; then
    # 同目录确保依赖 BASH_SOURCE 的相对路径不变。不改写原启动脚本。
    "$KVAF_PD_PYTHON" - "$launcher" "$env_file" "$version" <<'PY'
import os, re, shlex, subprocess, sys, tempfile
from pathlib import Path
src = Path(sys.argv[1])
lines = src.read_text().splitlines(keepends=True)
# 启动模板已加载固定版本的环境。生成副本时只保留本次构建的环境，避免旧路径覆盖新路径。
role_env = re.compile(r"source /[\w./-]+/kvaf-pd-[0-9a-f]{9}/" + re.escape(Path(sys.argv[2]).name))
lines = [line for line in lines if not role_env.fullmatch(line.rstrip())]
keys = r"KVAF_PD_(?:SDK_ROOT|BUILD_DIR|KVIP_ROOT|PYTHON)"
override = re.compile(r"^\s*(?:export\s+)?" + keys + r"=")
simple = re.compile(r"""^\s*(?:export\s+)?""" + keys + r"""=(?:"[^"]*"|'[^']*'|[^\s;&|]+)\s*(?:#.*)?$""")
for i, line in enumerate(lines):
    if override.match(line):
        if not simple.match(line) or line.rstrip().endswith("\\"):
            raise SystemExit(f"请手动检查启动脚本第 {i+1} 行，未改动原文件")
        lines[i] = ""
pos = int(bool(lines and lines[0].startswith("#!")))
lines.insert(pos, "source " + shlex.quote(sys.argv[2]) + " || exit 1\n")
text = "".join(lines)
subprocess.run(["bash", "-n"], input=text, text=True, check=True)
with tempfile.NamedTemporaryFile(mode="w", prefix=f"{src.stem}-{sys.argv[3]}-", suffix=".sh",
                                 dir=src.parent, delete=False) as copy:
    copy.write(text)
os.chmod(copy.name, 0o700)
print("启动副本已生成，服务尚未启动")
print("bash", shlex.quote(copy.name))
PY
fi
printf 'A_BUILD_OK 角色 %s\n环境文件 %s\n' "$role" "$env_file"
