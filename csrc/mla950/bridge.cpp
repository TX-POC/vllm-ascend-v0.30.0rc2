// SPDX-License-Identifier: Apache-2.0
// SFA test binding. A rejected call returns an empty list strictly before enqueue.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <array>
#include <cmath>
#include <vector>
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" int launchMla950(uint8_t**, void*, uint32_t, uint32_t, float, float);

namespace {
using Tensor = at::Tensor;
using Type = at::ScalarType;
using Shape = at::IntArrayRef;
constexpr auto F8 = Type::Float8_e4m3fn;
constexpr auto E8 = Type::Float8_e8m0fnu;
constexpr auto BF = Type::BFloat16;

bool plain(const Tensor& x, Type t, Shape shape) {
  if (x.scalar_type() != t || !x.sizes().equals(shape) || !x.is_contiguous()) return false;
  const auto format = at_npu::native::get_npu_format(x);
  return format == 2 || format == 0;  // ND or plain NCHW carrier
}

bool nz(const Tensor& x, int64_t k, int64_t n) {
  if (x.scalar_type() != F8 || x.storage_offset() != 0 || !x.is_contiguous()) return false;
  if (x.dim() == 4) return plain(x, F8, {n / 32, k / 16, 16, 32});
  return x.sizes().equals({k, n}) && at_npu::native::get_npu_format(x) == 29;
}

bool accept(at::TensorList x, const Tensor& cache) {
  if (x.size() != 14 || x[0].dim() != 2 || cache.dim() != 4 || cache.size(0) <= 0 || cache.size(0) > INT32_MAX ||
      cache.device().index() != c10_npu::current_device())
    return false;
  for (const auto& t : x) {
    if (t.device() != cache.device() || t.is_alias_of(cache)) return false;
  }
  const auto m = x[0].size(0);
  return m >= 4 && m <= 128 && m % 4 == 0 && plain(cache, F8, {cache.size(0), 128, 1, 656}) &&
         cache.stride(0) == 128 * 656 && plain(x[0], F8, {m, 6144}) && nz(x[1], 6144, 2048) && nz(x[2], 2048, 16384) &&
         plain(x[3], BF, {64, 192, 512}) && nz(x[4], 6144, 576) && plain(x[5], BF, {2048}) && plain(x[6], BF, {512}) &&
         plain(x[7], BF, {m, 64}) && plain(x[8], BF, {m, 64}) && plain(x[9], Type::Long, {m}) &&
         plain(x[10], E8, {m, 192}) && plain(x[11], E8, {2048, 192}) && plain(x[12], E8, {16384, 64}) &&
         plain(x[13], E8, {576, 192});
}

std::vector<Tensor> prolog(at::TensorList x, Tensor& cache, double epsCq, double epsCkv) {
  if (!accept(x, cache) || !(epsCq > 0 && epsCq < 1 && epsCkv > 0 && epsCkv < 1)) return {};
  const auto rows = x[0].size(0);
  const auto pages = cache.size(0);
  const auto bf = x[0].options().dtype(BF);
  std::vector<Tensor> out{at::empty({rows, 64, 512}, bf), at::empty({rows, 64, 64}, bf),
                          at::empty({rows, 2048}, x[0].options()), at::empty({rows, 64}, x[10].options())};
  // SplitN + queryNormFlag. Upper bound 100672 bytes/row plus alignment.
  auto ws = at::empty({16 * 1024 * 1024}, bf.dtype(Type::Byte));
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  // Capture owning handles, never a borrowed TensorList or pointers to stack temporaries.
  auto launch = [in = x.vec(), cache, out, ws, stream, rows, pages, epsCq, epsCkv]() -> int {
    std::array<uint8_t*, 20> p{};
    auto ptr = [](const Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    for (size_t i = 0; i < in.size(); ++i) p[i < 10 ? i : i + 1] = ptr(in[i]);
    p[10] = ptr(cache);
    for (size_t i = 0; i < out.size(); ++i) p[15 + i] = ptr(out[i]);
    p[19] = ptr(ws);
    return launchMla950(p.data(), stream, rows, pages, epsCq, epsCkv);
  };
  at_npu::native::OpCommand::RunOpApiV2("MlaPrologV3Opt", launch);
  return out;
}
}  // namespace

TORCH_LIBRARY(mla950, m) {
  m.def("prolog(Tensor[] inputs, Tensor(a!) cache, float eps_cq, float eps_ckv) -> Tensor[]");
}
TORCH_LIBRARY_IMPL(mla950, PrivateUse1, m) { m.impl("prolog", TORCH_FN(prolog)); }
