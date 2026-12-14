# KVAF Prefill 侧 HBM 测算与修复方案

[下载 Word 版](./KVAF-P-HBM.docx) · [下载诊断工具包](./KVAF-P-HBM-tools.zip)

GLM-5.3 W4A4　　昇腾 A5　　PD 分离　　DP8 × TP1 × EP8　　2026-12-14

**建议先保留 DP8 × TP1 和 133120 上下文，把 P 侧单步 token 上限从 4096 降至 3072，并固定 KV 块容量做复现。** 同时对照 Mooncake，单独测量 KVAF 的注册开销。业务若需立即恢复，先回到已跑通的 DP4 × TP2。

## 每张 P 卡的内存估算

| 项目 | 单卡结果 | 结论的适用范围 |
|---|---|---|
| 本地传输对象 | 160 个 Jetty 和 160 个 CQ | 按 8 个 D 端点和[双路 Pull 分组](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/distributed/kv_transfer/kvaf/pd/registration.py#L15-L33)推导，需核对部署日志。 |
| CQ 条目容量 | 160 MiB | [每个 CQ 请求 16384 项](https://github.com/TX-POC/KVAF-Develop/blob/2442347201c6dd659d79df9eaf165a329927add6/runtime/src/hbm_exporter.h#L101-L115)，假设每项 64 B。 |
| 三类队列合计 | 180 MiB 或 210 MiB | 两种条目尺寸假设，未计上下文及驱动分配。 |
| 相对 Mooncake 的 HBM 净增量 | 待测 | 须测同一张卡上两个实现的设备用量。仅凭队列数无法确定。 |

## 三次现象各说明了什么

| P 侧配置 | 现场记录 | 处理方向 |
|---|---|---|
| 0.90 | 启动时 KV 需要 6.79 GiB，仅可用 2.77–2.78 GiB。 | 容量检查差约 4.02 GiB。此时尚未进入队列注册。 |
| 0.95 | 运行时申请 768 MiB，设备剩余 485.61 MiB。 | 这一刻相差 282.39 MiB。还需查分配器复用和算子峰值。 |
| 0.945 | 仍为运行时 NPU OOM，缺少该次完整分配行。 | 不能沿用 0.95 的缺口。停止只靠调利用率试错。 |

在 64 B 示例中，即使收回全部 180 MiB 队列容量，也低于上一次 282.39 MiB 的表面差额。优先降低前向峰值，再根据实测决定是否改 SDK。

数据来自本次排查提供的启动配置与错误摘录。以下容量均按 1 MiB = 1,048,576 B，1 GiB = 1024 MiB 计算。结论限于 P 卡。D 侧只涉及协议配合。

## 1　每张 P 卡为什么会创建 160 对对象

本次 P 为 TP1，每卡一个活跃发送进程，各自连接全部 8 个 D 端点。主模型有 78 层，另有 1 层 MTP。配置为 cross_layer_pull=true、npu_hbm_push=false、source_tp0_only=false。P 上即使 kvaf_config.enabled=false，[PD Connector](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/distributed/kv_transfer/kvaf/pd/connector.py#L136-L172) 仍会创建发送端。

### 从层分组到硬件队列

[注册逻辑](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/distributed/kv_transfer/kvaf/pd/registration.py#L15-L33)将主模型层交替放到两个组，每组有 CPU Pull 和 NPU Pull 两个 Source。单层 MTP 只形成一个组，只用 NPU Pull。[发送端](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/distributed/kv_transfer/kvaf/pd/sender.py#L275-L357)对每个 D 端点分别注册。表中的 CPU 和 NPU 均表示访问 P 卡的路径。

| 每卡路径 | 组/端点 | Source 数 | 通道数 | MR 注册数 |
|---|---:|---:|---:|---:|
| 主模型 CPU Pull | 2 | 16 | 64 | 624 |
| 主模型 NPU Pull | 2 | 16 | 64 | 624 |
| MTP NPU Pull | 1 | 8 | 32 | 8 |
| 合计 | 5 | 40 | 160 | 1256 |

每个 Source 打开一个 Exporter。按[协议常量](https://github.com/TX-POC/KVAF-Develop/blob/2442347201c6dd659d79df9eaf165a329927add6/runtime/include/offload_protocol.h#L11-L14)，每个 Exporter 建立 4 个通道。[标准通道](https://github.com/TX-POC/KVAF-Develop/blob/2442347201c6dd659d79df9eaf165a329927add6/access_operator/include/direct_hccp/target_channel.h#L29-L65)每次创建 1 个 CQ 和 1 个 Jetty，发送和接收使用同一个 CQ。因此每卡是 8 × (2 + 2 + 1) × 4 = 160 对。8 张 P 卡合计 1280 个 Jetty、1280 个 CQ。

### 用已有日志先核对数量

每张卡应出现 cpu_source_groups=16、npu_source_groups=24。日志中的 groups=24 表示 8 × 3 个对端与层组的组合。每个主模型组合含两条路径，所以实际有 40 个 Source。

还可以按 physical 分别统计 [CPU_PULL_REFERENCE 和 HBM_READ_EXPORT](https://github.com/TX-POC/KVAF-Develop/blob/2442347201c6dd659d79df9eaf165a329927add6/runtime/src/hbm_exporter.h#L110-L129)，预期各 16、24 行，且每行 jettys=4。须使用一次完整冷启动，排除重试、重复收集和多机同号卡。

下面的命令可直接读原始启动日志，无需编译补丁。若缺失 stderr 或 SDK 日志格式不同，改用第 6 节的诊断补丁。

~~~bash
python3 p_queue_report.py K.log --cross on --existing
~~~

**MR 表示已注册的内存区域。** 同一个 Source 的其余层通过 AddMemory 复用通道。1256 次 MR 注册记录指向已有 KV 存储，不能按 1256 份 KV 计算。导入的远端句柄也不应再算一遍本地 CQ。

## 2　队列容量怎么算

[Exporter 的请求深度](https://github.com/TX-POC/KVAF-Develop/blob/2442347201c6dd659d79df9eaf165a329927add6/runtime/src/hbm_exporter.h#L101-L115)为 SQ 1024、RQ 1024、CQ 16384。CQ 保存完成事件，SQ 和 RQ 分别保存发送和接收工作请求。下表以 160 个通道计算，所有尺寸均为示例。

| 资源 | 请求条目总数 | 每项示例大小 | 名义容量 / 卡 |
|---|---:|---:|---:|
| CQ | 2,621,440 | 64 B | 160 MiB |
| SQ | 163,840 | 64 B 或 256 B | 10 或 40 MiB |
| RQ | 163,840 | 64 B | 10 MiB |
| 三项合计 | — | — | 180 或 210 MiB |

**每个 CQ 的名义容量为 16384 × 64 B = 1 MiB。** 若 CQE 为 32、64、128 B，每卡 CQ 依次为 80、160、320 MiB。64 B 取自[昇腾 950 社区资料](https://hwcomputing.csdn.net/6a8a5f7410ee7a33f29dddf4.html)作为参考，现场应优先读取实际驱动返回值。两种合计是示例，不能作为上下界。

### 可以代入现场参数的公式

~~~text
CQ (MiB) = N × Dcq × C / 1,048,576
SQ (MiB) = N × Dsq × S / 1,048,576
RQ (MiB) = Nr × Drq × R / 1,048,576
~~~

N 是通道数，Nr 是实际独立分配的 RQ 数。C、S、R 为每项占用的字节数，D 为各自深度。表中假设 Nr = N。默认参数下，每卡合计为 2.5 × C + 0.15625 × (S + R) MiB。8 卡按这两组假设合计 1440 或 1680 MiB。

### 哪些因素会改变实际 HBM

[接口返回的 cqe_size](https://github.com/TX-POC/KVAF-Develop/blob/2442347201c6dd659d79df9eaf165a329927add6/access_operator/include/direct_hccp/direct_hccp_abi.h#L150-L159)可用于校准 CQE。wqebb_size 表示基本块大小，一个逻辑 WQE 可能使用多个基本块。[标准 Jetty](https://github.com/TX-POC/KVAF-Develop/blob/2442347201c6dd659d79df9eaf165a329927add6/access_operator/include/direct_hccp/target_channel.h#L29-L65) 使用 ShareJfr 标志，需向驱动确认 RQ 是否独立分配。深度取整、页对齐和分配池也会改变实际字节数。

队列页可能位于主机或设备。[40 次上下文初始化](https://github.com/TX-POC/KVAF-Develop/blob/2442347201c6dd659d79df9eaf165a329927add6/runtime/src/hbm_exporter.h#L66-L78)、MR 元数据、对端导入、门铃及驱动缓冲另计。没有分配位置和对照数据，无法从 180 MiB 推导实际 HBM，或推导相对 Mooncake 的增量。

## 3　每一种改动能省多少

表内均按 CQE、SQ 和 RQ 每项 64 B，RQ 独立分配，SQ/RQ 深度保持 1024。最后一列相对首行计算，单位均为 MiB/卡。所有深度修改都属于验证方案。

| 方案 | 通道 | CQ 深度 | CQ 容量 | 合计 | 减少 |
|---|---:|---:|---:|---:|---:|
| 原配置 | 160 | 16384 | 160 | 180 | 0 |
| 关闭跨层 Pull | 96 | 16384 | 96 | 108 | 72 |
| 只减半 CQ | 160 | 8192 | 80 | 100 | 80 |
| 只改为 4096 | 160 | 4096 | 40 | 60 | 120 |
| 关闭并改 4096 | 96 | 4096 | 24 | 36 | 144 |

关闭跨层 Pull 后，每个 D 对端有主模型 CPU、主模型 NPU、MTP NPU 各一个 Source，每卡 24 × 4 = 96 对。CQ 减少 64 MiB，三类队列在第二组假设下从 210 降至 126 MiB，少 84 MiB。两项改动有重叠，收益应按新通道数重新计算。

若每个独立通道的驱动附加成本为 X MiB、每个 Source 的额外上下文为 Y MiB，关闭跨层 Pull 还可能少 64X + 16Y MiB。只有确认独立分配且落在 HBM 上，才可计入这两项。

### 为什么 0.945 仍可能失败

0.95 调到 0.945 对 91.75 GiB 卡只改变了约 469.76 MiB 的理论预算。实际 KV 块数、内存池和当步负载都会变化。0.95 报错时 Torch 预留约 85 GiB、已分配约 84.22 GiB，差额约 0.78 GiB，未必能供这一次申请复用。

该次设备已用量减去 Torch 预留量约为 91.75 − 85 − 485.61 / 1024 = 6.28 GiB。这里包含 HCCL、CANN、驱动以及其他进程，不能全归到 KVAF。

### 为什么基线和 TP2 可能跑通

[Mooncake](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L2673-L2679)向[进程内传输引擎](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py#L11-L40)注册 KV 存储，也会占用资源。两份脚本的 DP 启动方式、共享专家并行、C8 重排、HCCL 模式和并发上限曾有差异。TP2 可以分摊部分权重和中间张量。两组现象都符合单卡余量紧张，仍需逐项隔离。

## 4　先恢复 DP8 × TP1，再定位差额

**第一轮只改 P 侧。** 保留能复现 0.945 OOM 的全部参数与输入，先保存原始日志。业务不容中断时另启一组验证实例。P、D 仍用原协议，勿直接照搬仓库中 TP8 的启动脚本。

### 固定 KV 容量，限制单步计算量

优先使用原故障组的实际 KV 字节预算和块数。若无法还原，可先在测试环境用下面两项。数值 7381975040 是 7040 MiB，略高于历史单条长请求的 6.79 GiB 门槛，仅用于复现。对照组同样固定容量，保留 4096。

~~~text
--kv-cache-memory-bytes 7381975040
--max-num-batched-tokens 3072
~~~

[固定容量参数](https://github.com/vllm-project/vllm/blob/v0.30.0rc2/vllm/engine/arg_utils.py#L1220)会在 [P Worker](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/worker/worker.py#L568-L630) 中跳过自动预算计算，仍执行 profile_run。确认实际 blocks、storage_MiB 和最大请求容量，再发流量。若容量检查失败，按新日志上调到满足块对齐及调度要求的最小可用值。长请求分块预填充需可用。

| 观察结果 | 下一次只改一个因素 | 如何判断 |
|---|---|---|
| 3072 跑通 | 在相同 KV 下复测 3584、4096。 | 确定吞吐和显存余量都达标的最大档，保留长请求回归。 |
| 3072 仍失败 | 试 2048，保存失败栈和实际 tokens。 | 若小批也失败，优先测初始化、预热和首次通信的固定成本。 |
| 抓图时明显变大 | 单测主模型 --enforce-eager，移除冲突的抓图配置。 | 只改 MTP 的 eager 无法排除主模型图池。记录性能代价。 |
| 通信初始化异常高 | 另开一组，将 P 全部 rank 的 HCCL_BUFFSIZE 从 1024 改为 [400](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/scripts/p_start.sh#L36)。 | 检查通信域参数一致性和超时。用实测差值判断，不能按 624 MiB 记账。 |

若启动时没有 profile 标记，先确认是否指定了固定容量。自动预算下，减小单步 token 上限可能让更多空间被分给 KV。固定容量的目的是把前向峰值和 KV 池变化拆开。最终若恢复自动预算，需重新完成容量与峰值测试。

## 5　用对照实验测实际 HBM

把 Mooncake 与 KVAF 放在同一批 P 卡上依次冷启动。统一模型、量化、EP、TP、DP 启动方式、HCCL 环境、主模型与 MTP 图模式、前缀缓存、调度、C8 重排和共享专家并行。对齐 max_num_seqs、请求顺序、输入长度、并发与各 rank 的实际 tokens。逐卡核对 blocks 与原始 KV 存储。

### 最小实验矩阵

| 组别 | 实现 | 相对参照组的变化 | 回答的问题 |
|---|---|---|---|
| M | Mooncake | 固定 KV，单步 4096，基线 | 基线占用和真实峰值 |
| K | KVAF | 与 M 对齐，原 Pull 和深度 | 替换传输路径的净影响 |
| B | KVAF | 相对 K 只改为 3072 | 是否受单步峰值限制 |
| L | KVAF | 相对 K 关闭跨层 Pull | 少 16 个 Source 的总收益 |
| Q | KVAF | 相对 K 只改 CQ 深度为 8192 | 同样 160 对对象的深度成本 |

若 K 在预热后失败，仍可比较此前完整阶段。若要对比稳定运行，另以 3072 重做 M、K、L、Q。L 需要双端配合。Q 先通过第 7 节安全检查。每组建议至少 3 次冷启动，按相同物理卡和阶段取中位数，同时保留最差值。

### 分别报告三个差值

**系统净增量。** 同卡、同阶段取 used = total − free，计算 used(K) − used(M)。同时列出 reserved 和 KV 存储差，解释 Torch 池和布局影响。

**注册阶段增量。** outside = used − reserved。分别计算 after_kv_init 相对 before_connector 的 outside 增量，再用 K 减 M，即工具中的 init 差值。它包括此阶段其他非 Torch 活动。

**CQ 深度影响。** 计算 K 与 Q 的注册增量之差。64 B 模型预测少 80 MiB。结果接近时支持队列占用设备内存的判断。若差值很小，查主机内存、驱动池和深度取整。K 与 L 还同时改变上下文与并发，不能单独归因于 CQ。

建议保存每组每卡的卡号、DP rank、KV 块数、KV 存储 MiB、init、used、free、峰值分配量及首个失败阶段。在相同时间点记录设备外部监控和进程内存，交叉核对主机与设备分配。

## 6　部署采集工具与解读日志

工具包内含两份诊断补丁和两份 Python 脚本。使用已配置 CANN、torch_npu 的 Linux 测试环境。ASC、KVAF 和 TOOLS 分别指向插件、SDK 和解压目录的绝对路径。以下假定 SDK 已在 build-npu 完成配置。

### 在独立测试副本应用补丁

~~~bash
git -C "$ASC" apply --check "$TOOLS/p_hbm_probe.patch"
git -C "$KVAF" apply --check "$TOOLS/p_queue_probe.patch"
git -C "$ASC" apply "$TOOLS/p_hbm_probe.patch"
git -C "$KVAF" apply "$TOOLS/p_queue_probe.patch"
cmake --build "$KVAF/build-npu" --parallel 8
~~~

两种 Connector 都用带 P_HBM 的同一插件版本。KVAF 组将 kvaf_config.build_dir 和 PYTHONPATH 指向新构建及其 python 子目录，核对 `kvaf.__file__`、加载的原生库与构建版本。避免让自动安装脚本覆盖补丁。保留原始镜像用于回滚。

### 每次启动单独记录 stdout 和 stderr

~~~bash
cd "$TOOLS"
python3 p_queue_report.py K.log --cross on
python3 p_queue_report.py L.log --cross off
python3 p_hbm_compare.py M.log K.log
python3 p_hbm_compare.py Q.log K.log
~~~

将各组完整日志置于 TOOLS 目录，保留每个 DP rank 的原始标记。队列脚本默认每台 8 张 P 卡、8 个 D 端点，可用 --cards 和 --peers 修改。它统计成功创建的通道，按请求深度乘返回的 CQE 大小求和。CHECK、unknown 或退出码 2 时先查日志缺行、重复、重试及驱动是否返回尺寸。它不跟踪实时存活对象。

### 比较脚本中的 B−A 是第二个日志减第一个

init 已包含多个子阶段。KVAF 的 bind 含加载及绑定，peers 是 Runtime 就绪后到最后一个对端注册的增量，reg 仅覆盖注册回调。不可累加，也不要直接把 bind 与 Mooncake 的 reg 相减。

graph 为抓图时设备已用量变化。ext、free 和 used 为预热后绝对值。fwd 只反映采样到的前向开始时最低空闲量。失败时保留首条原始 OOM、时间、实际张量形状、rank 与栈。异步执行和采样可能漏掉算子内峰值。

## 7　修复 KVAF 的注册和队列开销

### 先用已有配置验证分组成本

在现有 kv_connector_extra_config 中合并下列字段。P、D 同时将 cross_layer_pull 设为 false，保持 npu_hbm_push=false。若原先启用 decode_priority_pull，还须在 D 关闭。先排空请求，再启动 D 并等待就绪，最后启动 P。

~~~text
P    {"cross_layer_pull": false}
D    {"cross_layer_pull": false, "decode_priority_pull": false}
~~~

[协议校验](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/distributed/kv_transfer/kvaf/pd/sender.py#L275-L357)要求两侧一致。[D 专用参数](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/distributed/kv_transfer/kvaf/pd/config.py#L64-L78)不能传给 P。若当前只能变更 P，跳过此组。核对每卡 CPU 和 NPU 通道各 32、64 个，MR 数不变。测传输耗时及 TTFT。TP1 每卡都是 TP0，切换 source_tp0_only 不会减少卡数。

### 再评估深度，保持每个 Source 四通道

**准入条件。** 核对该驱动允许的最小深度、实际取整、目标端哪些操作产生 CQE、收发共用 CQ 的最坏未消费事件数、异常完成和轮询停顿。若没有上界或溢出检测能力，维持 16384。SQ + RQ 的深度和本身不足以证明安全。

**隔离试验。** 只在测试版 hbm_exporter.h 将补丁中的 kProbeCqDepth 改为 8192，重新构建 P 使用的 SDK。保持其余条件不变。先测饱和 Pull、慢对端、取消、断链和恢复，再考虑 4096。任何丢完成、积压失控或数据不一致均立即回退。

**正式实现。** 在 P 的 CPU Pull、NPU Pull Source 构造路径显式传递可选深度至 Exporter。保留 16384 默认值和旧接口，按设备能力校验。记录生效值，非法配置启动即报错。新参数需要同步修改 Python 配置白名单、绑定和 C++，当前版本没有这个启动开关。

### 只有上下文成本显著时再实施复用

优先按物理卡、EID、传输模式和隔离域复用兼容上下文，独立保留各对端令牌、MR、通道和批次。禁止直接把协议常量 4 改成 1。若要合并通道，先实现双方协议协商和完成事件隔离，验证故障回收后再上线。

## 8　排查运行时 768 MiB 的申请

**先确认是哪一个算子抛错。** 768 MiB 只出现在 0.95 的记录中。不能把它当作 0.945 的申请量，也不能直接等同于一次传输缓冲。先从每卡首个失败栈和实际形状开始，排除后续通信异常。

### 用形状判断前向峰值

若命中 [MoE 的 DP AllGather](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/ops/fused_moe/prepare_finalize.py#L451-L463) 路径，可能先补齐到各 DP rank 的最大 token 数。若随后 [MXFP4 分发](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/ops/fused_moe/token_dispatcher.py#L348-L365)未携带缩放值，[MLP 量化](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/quantization/methods/w4a4/w4a4_mxfp4.py#L383-L399)可能在释放 BF16 输入前生成新的 FP4 激活。只有当本地实际参与计算的路由行数满足下式时，大小才吻合。

~~~text
4096 × 8 (DP) × 8 (top-k) × 6144 × 0.5 B = 768 MiB
~~~

假设行数随单步上限等比例下降，该张量在 3072 和 2048 时分别为 576 和 384 MiB。实际行数受专家切分、路由倾斜和填充影响。结合栈中 hidden_states、topk_ids 的形状和 dtype 验证。若不吻合，按真实失败算子重新计算。

### 依据观测选择代码修改

| 主导差异 | 处理方案及验证 |
|---|---|
| KV 字节数或块数不同 | 按 [PD 分配逻辑](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/distributed/kv_transfer/kvaf/pd/runner.py#L115-L151) 核对每层每 token 的主 KV 656 B、可选 indexer 132 B 及对齐开销。按底层存储去重，再比较。 |
| init 或 peers 增长显著 | 按每个对端的增量查固定初始化和新增连接。用 Q 校验深度影响，用 L 校验 Source 数量影响，再选第 7 节方案。 |
| 前向峰值不同 | 检查 [SFA 的 profile 分支](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/attention/sfa_v1.py#L1907-L1910) 是否跳过真实工作量。复放高峰批次，按失败栈缩短临时张量生存期或分块量化，保留流间依赖。 |
| 预留和分配差值持续增大 | 结合 inactive_split、重试次数与多轮曲线验证碎片或对象滞留。缺失指标不视为零。检查未释放批次，避免每步清缓存。 |

若需修正自动预算，在 [Worker 预算路径](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/vllm_ascend/worker/worker.py#L568-L630) 为 P 侧增加经过测量的预留，扣除已被 profile 计入的开销。预留后必须重新通过长请求容量校验。若两者不可兼得，先降低峰值或改变并行度。

## 9　回归、上线与回滚

### 合入前验证

在配置好依赖的插件目录运行下列测试。为新参数、默认值、非法深度、协议不一致和失败释放添加回归。SDK 侧覆盖 remote_offload、hbm_read_transport 与目标通道的创建、部分失败和关闭。模拟测试不能替代真实队列压力测试。

~~~bash
python -m pytest tests/ut/test_kvaf_pd*.py -q --tb=short
~~~

| 检查项 | 建议上线条件 |
|---|---|
| 容量与稳定性 | 8 张 P 卡全部通过 3 次冷启动，覆盖 133120 长度边界、短请求高并发、混合长度、前缀命中与未命中。目标负载至少持续 30 分钟，零 OOM、重试无持续增长。 |
| 数据正确性 | 小流量时 P、D 同时设置 diagnostics_requests=4 和 verify_kv=true。校验主模型、MTP、取消及重连。正式性能测试关闭诊断，检查输出与基线一致性。 |
| 通信可靠性 | 验证慢对端、链路中断、进程退出及重启。无 CQ 溢出、超时失联或坏数据。排空后无持续增长的队列、MR 和内存占用。 |
| 性能和余量 | 建议相对同负载可运行基线，吞吐下降不超过 5%，P99 TTFT 上升不超过 10%。记录最差卡的峰值、最低空闲量和波动。性能门槛按业务要求调整。 |

### 上线顺序和回退动作

先在独立 PD 实例小流量验证，再分批扩容。保留原 SDK、启动配置、镜像与压测输入。出现错误、卡死或性能越界时，停止分发新请求，等在途 DMA 完成并核对对端确认。完成状态未知时按[原有关闭流程](https://github.com/TX-POC/KVAF-Develop/blob/2442347201c6dd659d79df9eaf165a329927add6/runtime/src/hbm_exporter.h#L192-L212)隔离资源，避免提前释放 MR。

恢复原深度和镜像。若修改了跨层 Pull，双端同步恢复并按 D 后 P 的顺序启动。先回到已验证的 DP4 × TP2 或 Mooncake 服务。最后撤去探针，以无诊断版本复测。

版本依据为插件 fa4236ad6 与[构建脚本锁定的 KVAF](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/blob/fa4236ad60bbb1c6b5a8b5b6eb5b5d11222f9975/scripts/kvaf_dependency_versions.sh#L4-L5) 2442347201c6。工作区 SDK 为 2e9400976，部署时以实际加载的库为准。代码链接访问需要相应仓库权限。
