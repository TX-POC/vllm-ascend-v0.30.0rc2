#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Private build directory, supplied by preflight.py. The system OPP is untouched.
set -euo pipefail
cd -P "$(dirname "$0")/../.."
work=${1:?expected a temporary build directory relative to the checkout}
python_bin=${2:-python3}
cann=${ASCEND_HOME_PATH:?Source the CANN environment first}
cp -R csrc/mla950/vendor "$work/op_kernel"
git apply --no-index --directory="$work/op_kernel" csrc/mla950/reuse.patch

# Use the same Python and C++ ABI as the editable vLLM installation.
torch_dir=$("$python_bin" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent)')
npu_dir=$("$python_bin" -c 'from pathlib import Path; import torch_npu; print(Path(torch_npu.__file__).resolve().parent)')
abi=$("$python_bin" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
py_include=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("include"))')
bisheng -xasc --npu-arch=dav-3510 -std=c++17 -O2 -fPIC -shared -fno-strict-aliasing \
    -DASC_DEVKIT_VERSION_NUM=90201000 -I"$work/op_kernel" -I"$cann/include" -I"$cann/include/ascendc" \
    -I"$cann/include/ascendc/basic_api" -I"$cann/compiler/tikcpp/tikcfw" \
    -I"$cann/compiler/tikcpp/tikcfw/interface" -I"$cann/compiler/tikcpp/tikcfw/impl" \
    csrc/mla950/prolog.asc -L"$cann/lib64" -lascendcl -o "$work/libmla950_kernel.so"
"${CXX:-g++}" -std=c++20 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    -I"$torch_dir/include" -I"$torch_dir/include/torch/csrc/api/include" -I"$py_include" \
    -I"$cann/include" -I"$npu_dir/include" -I"$npu_dir/include/third_party/acl/inc" \
    csrc/mla950/bridge.cpp -L"$work" -lmla950_kernel -L"$npu_dir/lib" -ltorch_npu \
    -L"$torch_dir/lib" -ltorch_cpu -ltorch -lc10 -Wl,-rpath,'$ORIGIN' -o "$work/libmla950.so"
