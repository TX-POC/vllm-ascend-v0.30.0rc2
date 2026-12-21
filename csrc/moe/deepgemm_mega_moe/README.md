# DeepGEMM MegaMoE (Ascend 950) — W4A4 / W4A8 × 高吞吐 / 低时延

融合式 MoE 算子：一次调用内完成 **dispatch → GMM1 → SwiGLU → 量化 → GMM2 → combine**，
跨 EP rank 用对称内存（SymmBuffer）直接通信，不走 `npu_moe_distribute_dispatch_v2/combine_v2` 的分段调用。
对外给两种操作数对（**W4A4 `fp4xfp4`（默认）**、**W4A8 `fp8xfp4`**）和两种 kernel 形态
（**高吞吐** / **低时延**），同一份代码、env 可配。

本目录保存**仓内的算子差异文件 / 编译脚本 / 验证脚本**，供评审与复现；
运行时由 `vllm_ascend/ops/fused_moe/dg_mega_moe.py`（直接 `import deep_gemm`）加载。

---

## 0. 我们改了什么

相对 v0.30.0rc2 的上游，改动分两侧：

### 0.1 vllm-ascend 侧（纯 Python，不用重编）

| 文件 | 改动 |
|---|---|
| `vllm_ascend/ops/fused_moe/dg_mega_moe.py` | **新增**：DG MegaMoE 适配层。开关判定、激活量化（`npu_dynamic_mx_quant` + `x_sf` 位视打包）、SymmBuffer 复用、高吞吐/低时延 kernel 选择、权重 layout 转换的调用、非支持场景原样回落 CANN。deep_gemm 的导入路径：`VLLM_ASCEND_DG_MEGAMOE_DIR` → `<repo>/third_party/DeepGEMM-Ascend`（`scripts/install_dg_megamoe.sh` 装的）→ 已安装的那份 |
| `vllm_ascend/quantization/methods/w4a4/w4a4_mxfp4.py` | 新增 `get_deepgemm_mega_moe_weights()`：把每层专家权重转成 DG 的（fp4 打包值 + E8M0 scale 成对打包）layout |
| `vllm_ascend/ops/fused_moe/moe_comm_method.py` | 在三处 MegaMoe 调用点前判定是否接管（`use_mega_moe and dg_megamoe_enabled() and hasattr(quant_method, ...)`）→ `DgMegaMoeSession` |
| `vllm_ascend/ascend_config.py` | `VLLM_ASCEND_ENABLE_DG_MEGAMOE=1` 时**默认保留** `multistream_overlap_shared_expert=True`（共享专家侧流与 MegaMoe 并存，decode 必须；不用再单独配 env）。不开 DG 时仍是原行为（置 False）；`VLLM_ASCEND_ALLOW_MULTISTREAM_FUSED_MC2=1/0` 可显式覆盖两种行为 |
| `scripts/start_vllm_server.sh` | 增加 DG 段：`enable_dg_megamoe`（默认 `false`）、`dg_megamoe_low_latency`（默认 `1`）、`dg_megamoe_mma_type`（默认 `fp4xfp4`）、env 导出、可选的 `VLLM_ASCEND_DG_MEGAMOE_DIR` 前置 PYTHONPATH、`additional_config` 里的 `enable_fused_mc2=2` |
| `scripts/install_dg_megamoe.sh` | **新增**：DeepGEMM-Ascend 的外部依赖安装脚本（套路同 `scripts/install_kvip.sh`）——按固定提交 clone 到 `third_party/DeepGEMM-Ascend`、初始化子模块、覆盖 `op_kernel/`、调 `build.sh` 编译；只在 `VLLM_ASCEND_ENABLE_DG_MEGAMOE=1` 时需要（§5.1）。`scripts/install_vllm_in_container.sh` 里加了一行可选提示、`.gitignore` 里忽略 `third_party/DeepGEMM-Ascend/` |

接入是**隔离**的：三个开关默认不动（`enable_dg_megamoe=false`），不开时执行路径与上游一致；非 `w4a4_mxfp4` 量化方案即使开了也自动回落 CANN MegaMoe。

### 0.2 DeepGEMM 侧（`op_kernel/`，需编一次）

**W4A8（`fp8xfp4`）不需要覆盖层里的任何新代码**：上游 pin **`fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7`**
（2026-11 公共发布）的 MegaMoE 本身就是 fp8xfp4（W4A8）实现，而且已经带 `low_latency`（高吞吐 / 低时延两种 kernel）：
`deep_gemm.fp8_fp4_mega_moe` / `SymmBuffer`（`deep_gemm/mega/inference.py`）、launcher `csrc/jit_kernels/mega_moe.hpp`、
kernel 与调度/通信 `deep_gemm/include/deep_gemm/{mega_moe,scheduler/mega_moe,comm/mega_moe,simd/mega_moe}.hpp`、
`csrc/apis/mega_moe.hpp` 里的 `fp8_fp4_mega_moe`（签名已含 `low_latency`）——这些文件我们**一行没改**。
打开 W4A8 只是运行时换入口：`VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE=fp8xfp4`（脚本 `dg_megamoe_mma_type=fp8xfp4`），
用的还是同一份编译出来的 `_C.so`（一次编译同时支持两种 `mma_type`）。vllm-ascend 侧按 `mma_type` 选 PyTorch 入口：
`fp4xfp4` → `fp4_fp4_mega_moe` + `npu_dynamic_mx_quant`（FP4 激活），`fp8xfp4` → `fp8_fp4_mega_moe` + FP8 E4M3 激活（见 §1.2）。

`op_kernel/` 里是相对该 pin 的 **11 个差异文件**（按 DeepGEMM 仓库相对路径摆放，编译时覆盖到上游 checkout 上，见 §6），
全部是「加 W4A4（`fp4xfp4`）这条路径」或「CANN 9.2.1 编译兼容」：

| 文件 | 改动 | 影响哪条路径 |
|---|---|---|
| `csrc/apis/aclnn.hpp` | CANN 9.2.1 头文件里没有 `aclnn_gemm_syrk.h`：MegaMoE 用不到的 `batched_syrk` 换成 `TORCH_CHECK(false, ...)` 桩，并补上 `cubeMathType` 参数（CANN 9.3.0 上可自行还原） | 仅编译兼容（两条路径共用同一 `_C.so`，MegaMoE 不调用它） |
| `csrc/apis/mega_moe.hpp` | `mma_type` 断言放宽为 `A4 ? "fp4xfp4" : "fp8xfp4"`；新增 `get_symm_buffer_size_for_mega_moe_fp4`、`fp4_fp4_mega_moe` 两个绑定 | 共用：`fp8_fp4_mega_moe` 签名与行为不变 |
| `csrc/jit_kernels/mega_moe_w4a4.hpp` | **新增** W4A4 host launcher `launch_mega_moe_w4a4`（`MegaMoEW4A4Args`，JIT 名 `mega_moe_w4a4_c6`） | 仅 W4A4 |
| `csrc/python_api.cpp` | +1 行 `#include <array>` | 共用（编译） |
| `deep_gemm/__init__.py`<br>`deep_gemm/mega/__init__.py` | 导出 `fp4_fp4_mega_moe` | 共用（纯新增导入） |
| `deep_gemm/mega/inference.py` | `SymmBuffer` 接受 `mma_type in ('fp8xfp4','fp4xfp4')`；新增 `fp4_fp4_mega_moe`；`transform_weights_for_mega_moe(..., native_fp4=False)` 加 fp4 分支 | 共用：fp8 分支原样 |
| `deep_gemm/include/deep_gemm/mega_moe.hpp` | kernel 主体（高吞吐 / 低时延同一模板，`low_latency` 选 JIT 变体）；本次把拉取激活的 ub buffer 从固定 fp8 改成 `kPullA4 ? uint8_t : float8_e4m3_t`（+22/-6） | 共用：`kPullA4=false` 即原 fp8 路径 |
| `deep_gemm/include/deep_gemm/mega_moe_w4a4_c6.hpp` | **新增** W4A4 kernel（1370 行）：GMM1、GMM2 都是原生 FP4×FP4，中间激活经 `vf_swiglu_quant_mxfp4` 量化成 MXFP4 | 仅 W4A4 |
| `deep_gemm/include/deep_gemm/layout/mega_moe.hpp` | `Workspace` 参数化成 `WorkspaceT<A4>`（`using Workspace = WorkspaceT<false>` 保留 fp8 原名，`WorkspaceA4 = WorkspaceT<true>`）、`activation_row_bytes` | 共用：`Workspace` 即原样 |
| `deep_gemm/include/deep_gemm/simd/mega_moe.hpp` | 纯新增 `vf_swiglu_quant_mxfp4`（SwiGLU → MXFP4 打包；R106C1 bf16 边界，+203/-0），与 fp8 路径的 `vf_swiglu_quant` 并列 | 仅 W4A4 |

---

## 1. 两个版本 × 两种量化

### 1.1 高吞吐（HT）/ 低时延（LL）

| | 高吞吐 kernel | 低时延 kernel |
|---|---|---|
| 触发 | `low_latency=False` | `low_latency=True` |
| 适用 | chunked prefill / 大 batch（每 rank token 可到 `VLLM_ASCEND_DG_MEGAMOE_MAX_TOKENS`=4096） | decode（每 rank token ≤ 4096，且每 token 的专家互不相同；每专家 16 个 fast source slot） |
| 选择方式 | `VLLM_ASCEND_DG_MEGAMOE_LOW_LATENCY`（见 §2） | 同左 |

两种形态是**同一模板的两份 JIT 变体**，设备 kernel 在首次调用时现场编译（缓存 `DG_JIT_CACHE_DIR`）。

> ⚠️ **同一 EP group 内所有 rank 的一次 forward 必须选同一个版本**：
> `low_latency` 是每次 kernel 调用的入参，kernels 沿同一份 SymmBuffer 通信且槽位语义不同，
> 所以**不能让一部分 rank 走高吞吐、另一部分同时走低时延**（也不存在「prefill rank 用高吞吐、decode rank 用低时延」
> 在同一 EP group 内混跑）。`auto` / `adaptive` 两种自动模式都保证所有 rank 拿到同一个取值
> （`auto` 按节点角色、`adaptive` 用 DP 同步后的最大 token 数）；手工 `1` / `0` 由调用方保证各 rank 一致。

### 1.2 W4A4（`fp4xfp4`，默认）/ W4A8（`fp8xfp4`）

`VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE` 选操作数对，**默认 `fp4xfp4`**：

| 取值 | 输入激活 | 权重 | 中间激活（SwiGLU 后） | DeepGEMM 入口 | 备注 |
|---|---|---|---|---|---|
| `fp4xfp4`（默认） | MXFP4（E2M1 + E8M0/32） | MXFP4 | MXFP4 | `deep_gemm.fp4_fp4_mega_moe`、`SymmBuffer(..., mma_type='fp4xfp4')`、`transform_weights_for_mega_moe(..., native_fp4=True)` | W4A4；需要本目录 `build.sh` 编出的 DeepGEMM（`op_kernel/` 覆盖层） |
| `fp8xfp4` | FP8 E4M3 + E8M0/32 | MXFP4 | FP8 E4M3 + E8M0/32 | `deep_gemm.fp8_fp4_mega_moe`、`SymmBuffer(..., mma_type='fp8xfp4')` | W4A8；上游已有路径，行为不变 |

权重 layout 转换 / SymmBuffer / kernel 调用**三处读同一个 env**（`dg_megamoe_mma_type()` / `dg_megamoe_native_fp4()`）。
`fp4xfp4` 时若 DeepGEMM 里没有 `fp4_fp4_mega_moe` 会直接 `AttributeError`，**不会静默回退到 fp8**。

激活量化两条路径共用 `torch_npu.npu_dynamic_mx_quant(hidden, dst_type=...)`：
返回量化值 q（fp8: `[T,H]` e4m3fn；fp4: `[T,H/2]` `float4_e2m1fn_x2`）和 E8M0/32 的 scale（uint8 `[T,H/64,2]`）。
`x_sf` 的 `lo_even` 打包（低字节在前）就是 scale 字节的 int16 小端位视
（`s.contiguous().view(torch.int16).reshape(t, -1)`），与原 `lo | (hi << 8)` 逐位一致，且零 kernel。

### 1.3 形状与语义约束

| 项 | 约束 |
|---|---|
| 专家数 `E` | 被 EP world size 整除（每 rank `E/world`）；GLM-5.3 = 128，DSV4.1 = 384 |
| `hidden` H | H % 128 == 0（W4A4 要求 H % 64 == 0）；scale 按 32 分组 |
| `intermediate` I | I % 128 == 0（W4A4 要求 I % 64 == 0） |
| `topk` K | ≤ E；GLM-5.3 用 8，DSV4.1 用 6 |
| `num_shared_experts` | 必须 0：共享专家由 vLLM 侧另一条流（`multistream_overlap_shared_expert`）算 |
| 低时延 kernel | 每 rank token ≤ `VLLM_ASCEND_DG_MEGAMOE_LL_TOKEN_LIMIT`（默认 4096）、每 token 专家互不相同 |
| 激活 | 仅 SwiGLU：`gate=min(gate, clamp)`、`up=clamp(up, ±clamp)`、`v=silu(gate)*up`，再乘 route_weight（**在量化之前**） |
| 量化 | 每 32 元素 amax → E8M0；权重 scale 成对打包 int16 |
| 权重 scale 取值 | exponent 必须在 `0..248` 或 `255`（transform 会 +6，254 溢出报错） |
| 量化方案 | 仅 `w4a4_mxfp4` 实现了 `get_deepgemm_mega_moe_weights`；其它方案即使开了 DG 也自动走 CANN MegaMoe |

---

## 2. 开关

### 2.1 env

| env | 默认 | 作用 |
|---|---|---|
| `VLLM_ASCEND_ENABLE_DG_MEGAMOE` | `0` | `1` 打开 DG MegaMoe 接管（仅 `w4a4_mxfp4` 量化方案） |
| `VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE` | `fp4xfp4` | `fp4xfp4`（W4A4）/ `fp8xfp4`（W4A8） |
| `VLLM_ASCEND_DG_MEGAMOE_LOW_LATENCY` | 脚本里 `1`；代码兜底 `auto` | `1`=强制低时延（每 rank ≤4096 token）/ `0`=强制高吞吐 / `adaptive`=按本步 token 数自动切 / `auto`=按 PD 角色规则。`scripts/start_vllm_server.sh` 默认导 `1`；不经脚本直接开 `VLLM_ASCEND_ENABLE_DG_MEGAMOE=1` 且没设这个 env 时，代码按上游语义用 `auto`（单机恒高吞吐，不会撞低时延的 ≤4096 约束） |
| `VLLM_ASCEND_DG_MEGAMOE_ADAPTIVE_MAX_TOKENS` | `1024` | `adaptive` 的分界：DP 同步后每 rank 最大 token 数 ≤ 此值走低时延，否则高吞吐（上限 4096） |
| `VLLM_ASCEND_DG_MEGAMOE_LL_TOKEN_LIMIT` | `4096` | `auto` 模式选低时延 kernel 的容量上界（同时是低时延 kernel 的硬上限） |
| `VLLM_ASCEND_DG_MEGAMOE_MAX_TOKENS` | `4096` | SymmBuffer 的 `T_max`（每 rank） |
| `VLLM_ASCEND_DG_MEGAMOE_DIR` | 空 | 指定要用的 DeepGEMM-Ascend checkout（优先级最高，脚本会前置到 `PYTHONPATH`，`dg_mega_moe.py` 也会把它插到 `sys.path` 最前）；不设时用 `third_party/DeepGEMM-Ascend`（`scripts/install_dg_megamoe.sh` 装的），再没有才用环境里装的 `deep_gemm` |
| `VLLM_ASCEND_ALLOW_MULTISTREAM_FUSED_MC2` | 不设（DG 打开时默认保留多流） | 显式覆盖：`1` 保留、`0` 关闭 `multistream_overlap_shared_expert`。**一般不用设**——`VLLM_ASCEND_ENABLE_DG_MEGAMOE=1` 时自动保留（decode 的共享专家侧流，缺了约慢 8%） |

### 2.2 四种取值的判定逻辑

- `1`（脚本默认）：永远 `low_latency=True`。要求每 rank token ≤ 4096（超出会报错，不会偷换成高吞吐）。
- `0`：永远 `low_latency=False`（高吞吐），对任意 T ≤ `T_max` 都成立。
- `adaptive`：每次 forward 取 DP 同步后的 `num_tokens_across_dp` 最大值，≤ `VLLM_ASCEND_DG_MEGAMOE_ADAPTIVE_MAX_TOKENS`（默认 1024）
  → 低时延，否则 → 高吞吐。用的是 DP 同步后的 token 数，正常 step 下各 rank 必然拿到同一取值。
  日志：`[dg-megamoe] adaptive kernel -> low_latency / high_throughput ...`。
- `auto`（上游规则，也是代码在 env 未设时的兜底）：decode 节点且容量 ≤ `LL_TOKEN_LIMIT`（4096）→ 低时延，否则高吞吐。
  decode 节点的判定对齐框架 `_is_decode_only_node()` 的字段口径（但不要求 `recompute_scheduler_enable`）：
  `kv_connector == "DecodeBenchConnector"`，或 `kv_role == "kv_consumer"`，或 `kv_role` 缺省时 `is_kv_consumer and not is_kv_producer`；
  **单机（无 PD 分离）/ `kv_role == "kv_both"` → 恒为高吞吐**。容量指 SymmBuffer 的 `T_max`（`max_num_tokens_per_rank`，取不到时回退 4096，
  用 `<=` 比较，所以 4096 算放得下）。→ **`auto` 就是「prefill 节点高吞吐、decode 节点低时延」**。

**怎么选：按部署形态**

| 部署形态 | 推荐取值 | 原因 |
|---|---|---|
| 单机、decode 为主（KVAF 长上下文 decode，本次实测场景） | `1`（脚本默认） | 每 rank token 小；低时延 kernel 在小 T 快 1.45–1.66×（T=1 146 vs 93 µs、T=8 422 vs 255 µs、T=32 566 vs 341 µs；T=1024 才并轨，12-19 单算子扫描） |
| 单机、prefill 为主 / chunked prefill | `0` 或 `adaptive` | §4.1 的 prefill 收益是 `0` 测的（chunk 4096）；`1` 会让 4096 chunk 也走低时延（该档无对比数据，且 chunk > `T_max` 会直接 raise） |
| 单机、prefill + decode 混布（无 PD） | `adaptive` | decode 小 T → 低时延、prefill 大 T → 高吞吐，每步按 DP 同步后的 max token 判 |
| PD 分离 · prefill 节点（`kv_producer`） | `0`（或 `auto`） | P 节点永远是大 T；`auto` 在 P 节点也恒为高吞吐 |
| PD 分离 · decode 节点（`kv_consumer`） | `auto` 或 `1` | D 节点永远是小 T；dummy run 也跟着同一角色走。`auto` 在 PD 里就是 P→高吞吐、D→低时延 |

**dummy run 会影响选择吗**

- `adaptive` 的判据是 `num_tokens_across_dp.max()`（DP 同步后每 rank 最大 token 数），不是本 rank 的 `hidden.shape[0]`：
  DP padding / 空 rank 的 dummy forward 不会让各 rank 判出不同结果（一个 step 内大家看同一个数）。
- 两个启动期 dummy 的注意点：
  1. `profile_run` / graph capture 这类启动期 dummy 若没有 `num_tokens_across_dp` 摘要，`adaptive` 一律取**高吞吐**（常量，全 group 同值，
     并打一次 warning `adaptive: num_tokens_across_dp missing (startup dummy forward?) -> high_throughput`），不再依赖各 rank dummy 形状一致；
  2. 启动期的大 T dummy（`profile_run`，T=`max_num_batched_tokens`）在 decode 节点上会挑一次高吞吐、小 T dummy 在 prefill 节点上会挑一次低时延——
     只是让两个 JIT 变体各编一次（数十秒），不影响正确性。
- 按角色固定的 `1` / `0` 完全不受 dummy 形状影响；PD 上线后推荐按角色固定，`adaptive` 只留给单机混布。

> 验证状态：`1` 与 `0` 已在 e2e（§4）与算子级（§3.1）实测；`adaptive` / `auto` 的判定逻辑经 CPU 单测覆盖（29 项全过），
> 尚未在 8 卡服务上实跑（实测两轮都显式用 `0` / `1`）。

### 2.3 `scripts/start_vllm_server.sh` 顶部配置

| 配置 | 说明 |
|---|---|
| `enable_dg_megamoe=false` | `true` 时导出 `VLLM_ASCEND_ENABLE_DG_MEGAMOE=1`，并在 `additional_config` 写 `enable_fused_mc2=2`（v0.30.0rc2 归一成内部值 1）与 `multistream_overlap_shared_expert=true` |
| `dg_megamoe_mma_type=fp4xfp4` | 见 §1.2 |
| `dg_megamoe_low_latency=1` | 见 §2.2；这是脚本级默认，代码在 env 未设时的兜底是 `auto` |
| `model_path` / `local_ip` / `nic_name` / `device_ids` / `kvaf_*` 等 | 原有项 |

`multistream_overlap_shared_expert` 在 `VLLM_ASCEND_ENABLE_DG_MEGAMOE=1` 时**自动保留**（`ascend_config.py` 里判定，
日志 `Keeping multistream_overlap_shared_expert=True together with MegaMoe`），不需要再设专门的 env；
不开 DG 时它仍按旧行为被置 False（日志 `cannot be enabled at the same time`），那会让 decode 慢约 8%。
`VLLM_ASCEND_ALLOW_MULTISTREAM_FUSED_MC2=0` 可以手动退回旧行为。

开关链路：脚本顶部三个变量 → env → `additional_config["enable_fused_mc2"]=2`（v0.30.0rc2 才会置 `_EXTRA_CTX.use_mega_moe`）
→ `moe_comm_method.py` 判定 `use_mega_moe and dg_megamoe_enabled() and hasattr(quant_method, "get_deepgemm_mega_moe_weights")` → `DgMegaMoeSession`；
`dg_megamoe_enabled()` = env=1 且 `importlib.util.find_spec("deep_gemm")`。

---

## 3. 精度测试：怎么保证结果正常

### 3.1 单算子验证（`tests/validate_mega_moe.py`）

参考实现按 `deep_gemm/include/deep_gemm/simd/mega_moe.hpp` 的源码**逐步复刻了 kernel 的量化**，因此和 kernel 是「同口径」对拍：

1. 输入激活 x：用与 kernel 同一来源的 `torch_npu.npu_dynamic_mx_quant` 量化再按 E8M0/32 反量化；
2. GMM1 输出先落 BF16（`vf_swiglu_quant` 的 input 是 `bfloat16_t`），再 clamp + SwiGLU，再乘 route weight；
3. SwiGLU 结果按 kernel 的 E8M0 公式量化：fp8 路径 `amax→ceil-to-pow2/448→e4m3 RN sat`；
   fp4 路径先过 BF16 再 `e2m1 RNA`（`vf_swiglu_quant_mxfp4` 的 R106C1 边界）；
4. GMM2 FP32 累加 → BF16。

判据：per-rank **relative RMSE < 1%**、**cosine > 0.999**、非有限值 = 0、同输入重复 N 次逐位一致（CRC 相同，SDC 检查）。

2026-12-21 在 `.20`（CANN 9.2.1、torch_npu 2.10、单卡、EP=1、E=8/H=5120/I=2304/K=2/T=64）的结果：

| mma_type | kernel 版本 | cosine | relative RMSE | 重复一致 | 结论 |
|---|---|---:|---:|---|---|
| `fp8xfp4`（W4A8） | 默认 / `low_latency=1` / `low_latency=0` | 0.999996 | 0.29% | 是 | PASS |
| `fp4xfp4`（W4A4） | 默认 / `low_latency=1` / `low_latency=0` | 0.999996 | 0.29% | 是 | PASS |

> 注：如果把参考换成**不建模量化**的 bf16 稠密参考（早先脚本做法），cos 只有 0.97–0.99、rel_rmse 2.8%–23%，
> 判据必然不过——那是**参考不自洽**（fp8 中间激活 3 位尾数本身就有 ~3% 的相对误差，fp4 更粗），不是 kernel 精度问题。
> 换回 §3.1 的同口径参考后残差降到 0.29%（只剩 bf16 舍入与累加顺序的差异）。
> 同一份逐位参考脚本还在 `.20:/home/z00605689/tmp_pr83_verify/validate_ref_exact.py`（本地 `tmp/kvaf_bench/`）。

### 3.2 在线服务精度

| 场景 | 方法 | 结果 |
|---|---|---|
| **prefill + 高吞吐**（128K、GLM-5.3 w4a4、`fp4xfp4`、`low_latency=0`，12-20） | aisbench 同数据前缀；`acc_v4.py`（temp=0，非流式，端点 `/v1/chat/completions`） | **GSM8K 前 100 题 99/100**；QA 6 题中有唯一答案的 4 题全对（2 / 391 / 北京 / 东），Q1 重复发结果一致（确定性） |
| 长上下文召回（needle，130049 token 中段插密码） | 同上 | 本轮 `finish=length`（ctok=256，thinking 没走完）→ **不作证据**；hit 64640/130049=49.7% 只说明命中率按真实 token 前缀计算 |
| **decode + 低时延**（KVAF 128K、MTP3、128 专家、`fp4xfp4`、`low_latency=1`，12-19） | `/v1/chat/completions` temp=0 | `1+1`→2（两次一致）、首都→北京、`max_of_two` 代码正确；长 thinking 题（光合作用/23×17）在 reasoning 模式下会把 token 预算吃成 `content=null`，与 12-04 的已知现象一致 → 记为**弱证据** |

> GSM8K 唯一一题（Q012，`pred=12 gold=13`）是**题目歧义，不是精度问题**：题面问「Carlos 的柠檬树几年后开始赚钱」，
> 每年净赚 7.5、树苗 90 → 回本期 90/7.5=12 年；模型答 `12`（回本期），标准答案在 12 的基础上又 +1 说「第 13 年」。两者算的是同一件事，
> 只是「12 年回本」还是「第 13 年才开始赚」的口径差异；模型推理过程本身完全正确。

**证据强度（如实标注）**：目前最强的是「算子级同口径对拍 0.29% 残差（两量化 × 三版本选择）」+「端到端 GSM8K 99/100（greedy、答案级，唯一错题是题目歧义）」。
还缺：① GSM8K 200–300 题的更大样本（greedy、答案级）；② 真 needle（5 密码 × 3 深度，`max_tokens≥1024`，只判最终答案行）；
③ logprobs 级对照（top-1 一致率 / logprob 差）；④ `adaptive` / `auto` 的实跑。→ 卡空后按此顺序补。

---

## 4. 性能收益

> 口径说明：两次实测都是**同一台机（.16）、同一模型（`/home/models/GLM-5.3-w4a4c8-mxfp4`）、同数据、同批环境**下的 A/B。

### 4.1 高吞吐（prefill，前缀命中 ~95%，12-20）

**场景**：128K 长输入（`input 130012 token`，`output 1 token`）的 chunked prefill 压测，前缀缓存命中率固定 94.908%。

**数据与命中率**：固定数据集 `main_1024.jsonl`（1024 行，公共前缀 123392 token + 每行独有后缀 6620 token → 理论上限 94.907%）；
各 cc 档取前 `N=4×cc` 行；测量前用 `tail -n 8` 的非重叠 warm 集把 8 个 DP rank 全部预热到命中；
测前测后用 `/metrics` 的 `prefix_cache_queries_total / hits_total` 算实测命中率。**两臂 14 个数据点命中率全部 94.908%**（dg cc32/cc64 为 95.06%/94.96%，多出的几百 token 来自数据本身的同题重复）。

**配置**：DP8 / TP1 / EP8，`--max-model-len 131072`，`--max-num-batched-tokens 4096`（chunked prefill），
`--max-num-seqs 64`，`--block-size 128`，`--kv-cache-dtype fp8`，`--enable-prefix-caching`，`--gpu-memory-utilization 0.94`，
`--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"}`（V1 runner，`HCCL_OP_EXPANSION_MODE=CCU_SCHED`，`HCCL_BUFFSIZE=1600`）。
请求为 varlen stream 模式，每档 `N=4×cc` 条（cc=16→64 条 … cc=256→1024 条）。

**两臂**（只差 MoE 实现）：

| 臂 | MoE 路径 | additional_config | 关键 env |
|---|---|---|---|
| `base` | 框架默认 MoE（不启用 MegaMoE） | `multistream_overlap_shared_expert: true` | — |
| `dg_ht` | DeepGEMM W4A4 高吞吐（`fp4_fp4_mega_moe`，`low_latency=0`） | `multistream_overlap_shared_expert: true`、`enable_fused_mc2: 2` | `VLLM_ASCEND_ENABLE_DG_MEGAMOE=1`、`VLLM_ASCEND_DG_MEGAMOE_LOW_LATENCY=0`、`VLLM_ASCEND_DG_MEGAMOE_MMA_TYPE=fp4xfp4` |

两臂共用 `multistream_overlap_shared_expert: true`（dg 臂在 `VLLM_ASCEND_ENABLE_DG_MEGAMOE=1` 时已默认保留，不必再设 env）。

| cc | base TTFT avg (ms) | dg TTFT avg (ms) | ΔTTFT | base 吞吐 (in tok/s) | dg 吞吐 (in tok/s) | Δ吞吐 | base qps | dg qps |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 8671.8 | 8002.8 | **−7.7%** | 214,017 | 214,316 | +0.1% | 1.646 | 1.648 |
| 32 | 11173.8 | 9527.7 | **−14.7%** | 317,376 | 373,608 | **+17.7%** | 2.441 | 2.874 |
| 64 | 20730.2 | 17991.4 | **−13.2%** | 337,132 | 401,358 | **+19.1%** | 2.593 | 3.087 |
| 96 | 30342.7 | 26886.8 | **−11.4%** | 358,897 | 404,155 | **+12.6%** | 2.760 | 3.109 |
| 128 | 40144.0 | 35595.4 | **−11.3%** | 351,021 | 406,209 | **+15.7%** | 2.700 | 3.124 |
| 192 | 59425.8 | 52610.8 | **−11.5%** | 364,894 | 412,043 | **+12.9%** | 2.807 | 3.169 |
| 256 | 78923.0 | 69782.9 | **−11.6%** | 369,050 | 415,910 | **+12.7%** | 2.839 | 3.199 |

读法：
- 吞吐是 aisbench 的 `Input Token Throughput`（含命中缓存的 token，两臂 hit 相同故可比）；因为 hit 都是 94.91%，**实际计算 token 吞吐 ≈ 吞吐 × 5.09%**。
- 实际并发（aisbench 表里的 e2e 时间加权并发）两臂一致（13.2–224）→ 对比公平。
- **TTFT 与吞吐配对看**：任意一档 dg 都是 TTFT 降 7.7–14.7%、吞吐升 0.1–19.1%；cc16 两臂 e2e 时间几乎相同（38.88 vs 38.82 s），吞吐打平、TTFT −7.7% 属单点收益（该档有效并发只有 13–14，新算量小）。
- **profiling（dg_ht cc32，8 rank 平均，窗口纪律：warm 后 start_profile → cc32 测量轮 → 轮毕 stop_profile）**：
  每 rank 忙 kernel 53.36 s，其中 MegaMoE（`deep_gemm::mega_moe::mega_moe_impl<8,256,0,4096,8,6144,2048,false,2080>`）
  **24.72%（13.192 s，2400 calls，5.50 ms/call）**，是仅次于 KVAF 稀疏注意力的第二大块（27.15%）。
  调用数对账：32 forward/rank × 75 层 MoE = 2400。base 臂同口径 profiling 待补。

### 4.2 低时延（decode，KVAF 128K，12-19）

**配置**：KVAF on（DDR 128GiB、aiv-only、端口 28880–28887）、MTP3、128 专家（256 专家模型 + `n_routed_experts=128` 覆盖）、
`benchmark.py --input-tokens 130000 --output-tokens 1024 --levels 1,2,4,8`（level = 每 rank 并发，8 DP）。
本表是「修后」的值（两处修复：`quantize_hidden` 的 sf 打包改位视（省掉 43 µs/次的 7 个小算子）、
`ascend_config` 保留 `multistream_overlap_shared_expert`（找回侧流））。

| BS/DP | base TPOT ms / TPS / TTFT ms / E2E ms | DG（`fp4xfp4`，`low_latency=1`）TPOT / TPS / TTFT / E2E | 变化 |
|---|---|---|---|
| 1 | 9.371 / 853.7 / 1190.3 / 10696.8 | **8.793 / 909.8 / 939.3 / 9982.4** | TPOT −6.2%，TPS +6.6%，TTFT −21.1%，E2E −6.7% |
| 2 | 9.731 / 1644.2 / 1284.3 / 11452.8 | **9.558 / 1674.0 / 1189.3 / 11181.3** | TPOT −1.8%，TPS +1.8%，TTFT −7.4%，E2E −2.4% |
| 4 | 11.160 / 2867.5 / 1674.7 / 13877.7 | **10.877 / 2942.0 / 1575.3 / 13713.6** | TPOT −2.5%，TPS +2.6%，TTFT −5.9%，E2E −1.2% |
| 8 | 12.955 / 4940.2 / 2981.0 / 18375.9 | **12.356 / 5179.6 / 2607.3 / 16975.5** | TPOT −4.6%，TPS +4.8%，TTFT −12.5%，E2E −7.6% |

kernel 级对账（dp0，同窗口）：DG `mega_moe_impl` **126 µs/次** vs base MoE 链（Dispatch 0.111 + Combine 0.168 + GroupedMatmulSwigluQuantV2 0.243 + GroupedMatmulV4 0.111 s / 3588）**176 µs/次**。
BS/DP=16 不可用（KVAF 逻辑容量 `3088 pages×128×ratio(5)≈1.976M token < 16×128K` → 驱逐退化成全量 prefill；要 16 需把 `kvaf_logical_history_to_target_ratio` 提到 6）。

---

## 5. 编译

验证环境（本次实测）：CANN **9.2.1**、Python 3.12、torch_npu 2.10、aarch64。

### 5.1 DeepGEMM-Ascend（两种 MMA × 两个版本共用同一份构建）

DeepGEMM-Ascend 是**独立仓库**（`github.com/deepseek-ai/DeepGEMM-Ascend`），vLLM-DSA 仓库（任何分支）都不带它的源码；
我们的 11 个差异文件在本目录的 `op_kernel/` 里。拉完 vLLM-DSA 之后，**一条命令**装好（clone 固定提交 + 子模块 + 覆盖 `op_kernel/` + 编译）：

```bash
# 在仓库根目录（容器内或宿主）
bash scripts/install_dg_megamoe.sh                 # 默认 MAX_JOBS=8；可用 --jobs N 或 MAX_JOBS=N
```

脚本做的事（套路同 `scripts/install_kvip.sh`）：

1. `git clone --no-checkout --branch main https://github.com/deepseek-ai/DeepGEMM-Ascend.git third_party/DeepGEMM-Ascend`
   再 `git checkout --detach fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7`（已有同提交检出就复用；不同提交会把旧目录备份成
   `third_party/DeepGEMM-Ascend-backup.*`）。`DG_MEGAMOE_REPO_URL` / `DG_MEGAMOE_BRANCH` / `DG_MEGAMOE_REVISION` 可覆盖（内网镜像用）。
2. `git submodule update --init --recursive`（deep-jit `18fe520` / magic_enum `b233b96` / clangd-ascend `f407eca`）。
3. `cp -a csrc/moe/deepgemm_mega_moe/op_kernel/. <checkout>/`。
4. `bash csrc/moe/deepgemm_mega_moe/build.sh <checkout>`（覆盖 + `python3 setup.py build_ext --inplace --force`）。

`--source-only` = 只到第 3 步（不编译）；`--checkout DIR` = 用已有 checkout（如 `.16` 的 `DeepGEMM-W4A4-r107b`）。
编完**不用手动设 `PYTHONPATH` 也不用 `pip install`**：`VLLM_ASCEND_ENABLE_DG_MEGAMOE=1` 时 `dg_mega_moe.py` 会把
`third_party/DeepGEMM-Ascend` 插到 `sys.path` 最前（压过镜像里可能装的旧 `deep_gemm`）；`VLLM_ASCEND_DG_MEGAMOE_DIR` 优先于它。

等价的纯手工步骤（不经过 install 脚本）：

```bash
git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git ~/DeepGEMM-Ascend
git -C ~/DeepGEMM-Ascend checkout fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
git -C ~/DeepGEMM-Ascend submodule update --init --recursive
bash csrc/moe/deepgemm_mega_moe/build.sh ~/DeepGEMM-Ascend      # 产出 deep_gemm/_C.cpython-312-aarch64-linux-gnu.so（约 7.8 MB）
```

前置 / 编译器：
- `ASCEND_HOME_PATH` 指向 CANN（9.2.1 或 9.3.0）、Python 3.12、torch_npu 2.10（本次实测环境）、`tree-sitter==0.25.2 tree-sitter-cpp==0.23.4`。
- **编译器选择顺序**（`build.sh`）：显式 `CC`/`CXX` → `/opt/openEuler/gcc-toolset-14/root/usr/bin/g++` → CANN `tools/hcc/bin/aarch64-target-linux-gnu-g++` → 系统 `g++`。
  CANN hcc 那个 g++ 的 sysroot 缺 `elfutils/libdwfl.h`，`deep-jit` 直接编不过（9.2.1 / 9.3.0、.20/.16 都复现），所以有 gcc-toolset-14 就优先用它。
- 设备 kernel 走 **JIT**：首次调用现场编译，缓存目录 `DG_JIT_CACHE_DIR`（默认 `~/.dg_jit_cache`）。
- CANN 9.2.1 的 aclnn 头里没有 `aclnn_gemm_syrk.h`：`op_kernel/csrc/apis/aclnn.hpp` 把 MegaMoE 用不到的 `batched_syrk` 换成 `TORCH_CHECK(false, ...)` 桩。
- 别把编出来的 `.so` 提交进仓库：它和 CANN 9.2.1 / torch_npu 2.10 / aarch64 绑定，放镜像或内部制品。
- 12-21 已用 pristine 上游 clone（`fd5d22d` + 子模块 pin）+ `op_kernel/` 覆盖层干净重建并通过单算子对拍（§3.1）。

### 5.2 vllm-ascend 侧（纯 Python）

```bash
# 容器内，仓库根目录
bash scripts/install_vllm_in_container.sh      # 安装 vllm + vllm-ascend（editable）及扩展
# 要开 DG MegaMoe（VLLM_ASCEND_ENABLE_DG_MEGAMOE=1）再装一次外部 DeepGEMM：见 §5.1
bash scripts/install_dg_megamoe.sh
# 或跑源码树：export PYTHONPATH=<仓库根>:$PYTHONPATH
```
合入后 vllm-ascend 侧**不需要再编译**（全是 Python）；装了 `install_dg_megamoe.sh` 后 `dg_mega_moe.py` 自己会找到
`third_party/DeepGEMM-Ascend`。

### 5.3 KVAF / KVIP（decode 前缀缓存，可关）

```bash
bash scripts/install_kvip.sh     # 按 scripts/README.md 的固定提交构建 KVAF/KVIP 到 third_party/
```
`kvaf_enabled=false` 时无需 KVIP/KVAF，也不需起 CPU 服务。

---

## 6. 怎么调用使用

### 6.1 起服务

```bash
# 容器内，仓库根目录，先 source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash scripts/start_cpu_services.sh thp     # kvaf_enabled=true 时起 KVAF CPU 服务（每换配置前先 stop 上一套）

# 可选：DeepGEMM checkout 不在 third_party/ 也不在 site-packages 时才需要指定
export VLLM_ASCEND_DG_MEGAMOE_DIR=/path/to/DeepGEMM-Ascend
# 然后在 scripts/start_vllm_server.sh 里设 enable_dg_megamoe=true / dg_megamoe_low_latency / dg_megamoe_mma_type
# （共享专家侧流在 DG 打开时自动保留，不用再配 VLLM_ASCEND_ALLOW_MULTISTREAM_FUSED_MC2）
bash scripts/start_vllm_server.sh
```

冒烟与压测：

```bash
bash scripts/test_model_curl.sh                     # 短/长输出与 prefix 命中冒烟
python3 scripts/benchmark.py --base-url http://127.0.0.1:8080 --model glm \
  --input-tokens 130000 --output-tokens 1024 --levels 1,2,4,8
```

### 6.2 直接调用算子（写单测/新接入时的最小示例）

```python
import deep_gemm, torch, torch_npu

# 1) 权重（只做一次）：MXFP4 打包值 + E8M0/32 scale -> DG layout
l1, l2 = deep_gemm.transform_weights_for_mega_moe((w1_p, w1_s.view(torch.int16)),
                                                  (w2_p, w2_s.view(torch.int16)),
                                                  native_fp4=True)   # fp4xfp4；fp8xfp4 用 False
# 2) 对称内存：mma_type 决定 x / 激活的量化格式；num_shared_experts 必须 0
buf = deep_gemm.SymmBuffer(group, E, T_max, K, H, I, num_shared_experts=0, mma_type="fp4xfp4")
# 3) 填输入：x 用 npu_dynamic_mx_quant 量化（fp4: dst_type=float4_e2m1fn_x2），x_sf 为 scale 的 int16 位视
q, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float4_e2m1fn_x2)
buf.x[:T].copy_(q.view(torch.int8))
buf.x_sf[:T].copy_(s.reshape(T, -1).contiguous().view(torch.int16))
buf.topk_idx[:T].copy_(topk_ids); buf.topk_weights[:T].copy_(topk_weights)
# 4) 调用：low_latency 每次传入，同一 group 内所有 rank 必须同值
y = torch.zeros((T, H), dtype=torch.bfloat16, device="npu")
deep_gemm.fp4_fp4_mega_moe(y, l1, l2, buf, activation_clamp=7.0, low_latency=True)
```
完整可运行版本见 `tests/validate_mega_moe.py`；服务里由 `vllm_ascend/ops/fused_moe/dg_mega_moe.py` 的 `DgMegaMoeSession` 做同样的事。

---

## 7. 单算子测试脚本怎么用

```bash
# 两种量化 × 两个 kernel 版本（默认不传 low_latency 由 deep_gemm 选）
torchrun --nproc_per_node=1 <本目录>/tests/validate_mega_moe.py \
  --experts 8 --hidden 5120 --intermediate 2304 --topk 2 --tokens 64 --repeats 2 \
  --mma-type fp4xfp4
torchrun --nproc_per_node=1 <本目录>/tests/validate_mega_moe.py \
  --experts 8 --hidden 5120 --intermediate 2304 --topk 2 --tokens 64 \
  --mma-type fp8xfp4 --low-latency 1

# 多卡 EP（每 rank E/world 个本地专家）
torchrun --nproc_per_node=4 <本目录>/tests/validate_mega_moe.py \
  --experts 384 --hidden 5120 --intermediate 2304 --topk 6 --tokens 2048 --repeats 3

# 只做确定性与非有限值检查（不跑参考，快）
torchrun --nproc_per_node=1 <本目录>/tests/validate_mega_moe.py --skip-ref --experts 8 ...
```

参数：`--experts/--hidden/--intermediate/--topk/--tokens/--repeats/--clamp`、
`--mma-type {fp4xfp4,fp8xfp4}`（默认 `fp4xfp4`）、`--low-latency {0,1}`（不传 = 由 deep_gemm 选）、`--skip-ref`。
每个 rank 打印一行 JSON（`cosine / rel_rmse / crc_unique / nonfinite / pass`），rank 0 再打一行 `MEGA_MOE_SUMMARY`。
参考对拍的量化建模见 §3.1；判据：cos > 0.999、relative RMSE < 1%、非有限值 0、重复 CRC 唯一。

注意：跑之前要 `export PYTHONPATH=<DeepGEMM checkout>` 和 `DG_JIT_CACHE_DIR`（否则会重新 JIT，第一轮慢）；
`--low-latency 1` 只对 `--tokens` ≤ 4096 有效。

---

## 8. 已知问题 / 待办

1. **每个 rank 一次 forward 只能用一种 kernel**：`low_latency` 必须全 group 一致（见 §1.1），高吞吐与低时延不能同时并行。
2. **`adaptive` / `auto` 未在 8 卡服务上实跑**：逻辑有 CPU 单测（29 项），但收益/行为还没有 e2e 数据。
   已做的加固：`auto` 容量判定改 `<=`、decode 节点判定对齐框架字段口径（`DecodeBenchConnector` / `kv_role is None` 的 consumer 字段）、
   `adaptive` 在 `num_tokens_across_dp` 缺省时一律取高吞吐并打一次 warning。
3. ~~`build.sh` 的编译器选择~~（已做）：现在按 `CC/CXX` → `gcc-toolset-14` → CANN `hcc` → 系统 `g++` 选，不再踩 `elfutils/libdwfl.h`；`install_dg_megamoe.sh` 还会自动初始化子模块。
4. **负载倾斜是弱点**：8:1 专家倾斜在 8192 tok/card 时是均匀分布的 7.36×；EP 锁步等最慢 rank。
5. ~~共享专家旁路默认关~~（已改）：`VLLM_ASCEND_ENABLE_DG_MEGAMOE=1` 时 `ascend_config` 默认保留 `multistream_overlap_shared_expert=True`（不再需要 `VLLM_ASCEND_ALLOW_MULTISTREAM_FUSED_MC2=1`）；不开 DG 时仍按旧行为关闭。
6. **DG 只接在 `w4a4_mxfp4`**：权重 layout 转换只有它实现（见 §1.3）。
7. **KVAF 容量**：`kvaf_logical_history_to_target_ratio=5` 时 BS/DP=16 会驱逐退化成全量 prefill（要 16 需提到 6）。
8. **精度待补**：base 与 dg 的同题配对（GSM8K 200–300）、真 needle（多密码×多深度）、logprobs 对照；W4A8 只有算子级数据，e2e 待跑。
9. **`validate_mega_moe.py` 的参考依赖 kernel 的量化公式**：kernel 量化实现变了要同步改参考（§3.1 的 4 步）。

---

## 9. 目录结构

```
<repo>/
├── scripts/install_dg_megamoe.sh   # 装外部 DeepGEMM-Ascend（clone 固定提交 → 子模块 → op_kernel → build.sh）
└── csrc/moe/deepgemm_mega_moe/
├── README.md                 # 本文件
├── build.sh                  # 覆盖 op_kernel/ 到 DeepGEMM checkout 并编译
├── op_kernel/                # DeepGEMM fork 相对上游 pin 的 11 个差异文件（按 DeepGEMM 路径摆放）
│   ├── csrc/apis/aclnn.hpp
│   ├── csrc/apis/mega_moe.hpp
│   ├── csrc/jit_kernels/mega_moe_w4a4.hpp        # W4A4 host launcher（JIT 名 mega_moe_w4a4_c6）
│   ├── csrc/python_api.cpp
│   └── deep_gemm/
│       ├── __init__.py
│       ├── mega/{__init__.py, inference.py}
│       └── include/deep_gemm/
│           ├── mega_moe.hpp                      # kernel 主体（HT/LL 同一模板）
│           ├── mega_moe_w4a4_c6.hpp              # W4A4 kernel（原生 FP4×FP4 + MXFP4 中间激活）
│           ├── layout/mega_moe.hpp
│           └── simd/mega_moe.hpp                 # vf_swiglu_quant (fp8) / vf_swiglu_quant_mxfp4 (fp4)
└── tests/
    └── validate_mega_moe.py  # 单算子验证（kernel-exact 参考对拍）
```
