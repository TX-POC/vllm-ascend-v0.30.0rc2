# KVAF PD 性能工具：本地实现与使用记录

更新日期：2026-11-17。依据：[v1.9 设计](DESIGN.md)，沿用请求用途筛选，增加请求 ID 联动双行时序、按层传输核验、负载与 TPS，并精简重复视图。新增同部署 P 多 DP 分析、固定结果覆盖和本轮客户端集合隔离。本文记录实现、使用方法及验证边界。

## 1. 当前交付边界（第四批）

在有界采集、终端分析和请求观察基础上，已具备可选 Proxy 观察和较大 Trace 的资源检查；本轮将展示统一为概览、请求 ID 联动时序及按层传输核验。
第四批增加真实请求用途标签：明确区分请求预热、正式测试、profiling 与未知用途，分析默认只统计正式请求。
采集使用仓库自有的 KVAF-PD 组件和示例 Proxy。D 准入诊断额外读取 Ascend RecomputeScheduler 的等待队列决策，未修改上游 vLLM、KVAF SDK、K 服务或原部署脚本。
原始 KV 读写、事务、完成判定、异常、恢复和资源释放仍由原业务代码执行。
采集不增加设备同步、SDK 调用、READ、控制 RPC、KV 内容检查或路由操作。

**只统计真实请求阶段。** 没有实例启动、模型加载、通用内存池、MR 注册/导入、建链/探测、图捕获或预热的计时与报表。
hello/register/detach 直接透传；没有真实请求绑定的 dummy forward 不生成计算事件。
身份、层类型和时钟标签只是关联元数据。

同步 Decode 组批是另一个默认关闭的压测功能，会主动推迟完成放行；其配置、容量约束与验证边界见 [同步 Decode 组批说明](DECODE_BATCH.md)。它不改变被动采集开关的含义。
请求汇总已并入原 Proxy 的 HTTP 端口，原 `kvaf_pd_proxy.sh` 和可选采集入口共用一份实现；不再启动独立请求协调器。D 从请求的 metaserver 地址得出回调地址；K 初始化协调器只在共享端口部署需要时启用。

| 已接入观察点               | 实际计时依据与边界                                                                                                                |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| D 请求 block 绑定与通告    | 原 `update_state_after_alloc` 回调、绑定完成点及原 metaserver 调用；回调在物理分配之后，不能称作完整内存分配耗时                  |
| P 请求、发送排队和生产等待 | 原请求绑定、executor 提交/执行、原 production event 的一次同步调用；不新增 event 或同步                                           |
| `TRANSFER_ELIGIBLE`        | 原生产等待已完成、请求/源/路由信息具备，进入源组 operation 之前；是 Host 已观察到的编排起点，不声称是设备最早就绪时刻             |
| P 控制交互                 | 原 plan/pull/complete/status/cancel 调用，保留同一 P Host 时钟的原完成回执                                                        |
| D 请求内部阶段             | 原 seed 等待、Runtime 锁等待、compute dependency、CPU Prepare/Submit/Wait/Commit/Publish、NPU READ/恢复调用                       |
| 完成里程碑                 | 原 SDK 返回及原状态检查成功后才记录 HBM/CPU Pull done、DDR committed/published；CPU READ 完成不等于 DDR 已发布可读                |
| D 接收门控与 Decode        | 原请求接收发布成功后记录 gate；首轮包含该请求的 target Host forward 入口记录 `D_DECODE_STARTED`，不冒充设备开始时间               |
| Target/MTP 与实际 batch    | 层类型取自原 `offload_main`；计算/生产等待 span 只存一份，以 membership 关联采样请求；实际逻辑 batch 包含未采样成员，不除以 batch |
| 客户端证据                 | 导入已有发送工具的发送、首输出、完成和实际输出数；按精确 ID/代次关联，不按时间接近或 prompt 猜测                                  |
| Proxy 阶段                 | 原 handler 入口、D 选择/派发、metaserver 汇合、P task 排队/执行、原 P/D HTTP 调用及响应流关闭                                     |

`D.metaserver_transport` 包含原 HTTP 处理和等待；远端可能完成 P 计算后才返回，不能当作纯信息编码或网络耗时。
原接口不暴露 HTTP 状态时，只能证明原方法返回，不能据此宣称 HTTP 200。
P/D Host forward 返回跨度也不等于设备 kernel 执行耗时。

原 Sender 控制包装不能观察 Proxy 内部边界，因此仅在示例 Proxy 增加默认 None 的对象级入口。
可选启动器复用原 FastAPI app、lifespan、参数、路由及重试，不复制处理流程或修改模块全局方法。
普通 Proxy 不导入采集模块或创建采集资源。Proxy 同样不采集任何实例阶段。

当前主表在新版 `layer/detail` 采集下采用 `transfer_eligible_to_ack`，同时保存 `pull_rpc_compat` 供对照。
主表从同一 eligible 点计至该路径最后一个成功 Pull 回执或 Push WRITE 返回 done，包含后续源组等待、Plan 和控制交互。兼容字段保留原名，Push 下对应 WRITE 的主机调用区间。
该路径原本无任务时保持无样本，不补零。完整请求缺少 eligible 或完成证据时不以 RPC 数值替代主指标。
旧采集或 `stage` 档明确标示兼容口径，缺少逐层证据时四组有效 N 为零。

核心四组为 t1/t2 的请求层和请求累计 mean/P90/P99/有效 N。
同请求同层先合并并行贡献者的区间包络，再累加 chunk；请求累计为所有层之和，不是请求墙钟时间。
各阶段分布使用每请求同名成功区间的并集；不同阶段可能重叠，不能相加得到 E2E 或把各阶段 P99 拼成请求。

## 2. 文件与可插拔接入

| 文件                                                       | 作用                                                                        |
| ---------------------------------------------------------- | --------------------------------------------------------------------------- |
| `scripts/kvaf_pd_performance.py`                           | 标准库配置、请求采样、有界队列/写盘、P 控制观察、D 全窗口 batch 直方图      |
| `scripts/kvaf_pd_performance.json`                         | 唯一采集配置文件，随仓默认 `enabled=false`                                  |
| `scripts/kvaf_pd_request_observer.py`                      | 请求身份、真实里程碑、共享 batch、Target/MTP 及阶段观察，状态只保存有界标量 |
| `scripts/kvaf_pd_admission.py` 和 `kvaf_pd_admission_report.py` | D 端准入决策、首个阻塞快照、Metadata 派发及离线统计                       |
| `scripts/kvaf_pd_client_records.py`                        | 导入已有 JSON/JSONL/benchmark 结果，精确关联客户端证据                      |
| `scripts/kvaf_pd_request_phase.py`                         | 在长度识别和聚合前按显式用途及精确请求/代次筛选，拒绝冲突标签               |
| `scripts/kvaf_pd_proxy_observer.py`                        | 有界 Proxy 身份、共享请求批与 Host 阶段，不保存请求正文或重新解析 token     |
| `scripts/kvaf_pd_performance_proxy.py`                     | 可选 Proxy 入口，复用原应用和原命令行参数                                   |
| `scripts/kvaf_pd_transfer_stats_connector.py`              | 可选 Connector，给选中的对象安装 observer；关闭配置不创建采集资源           |
| `scripts/kvaf_pd_transfer_stats.py`                        | 保留原 v1 分析/compare，增加 summary/export-trace 入口                      |
| `scripts/kvaf_pd_performance_report.py`                    | schema 1/2/3 快照、四组统计、请求阶段、关联与单文件 Trace                   |
| `scripts/kvaf_pd_stage_breakdown.py`                       | 离线逐请求阶段矩阵、业务阶段主值及各列 mean/P90/P99/有效 N                  |
| `scripts/kvaf_pd_trace_links.py`                           | 精确控制身份、已知程序顺序和元数据交接；歧义不连线，不估计跨机网络耗时      |
| `scripts/kvaf_pd_layer_observer.py`                        | 可选、默认关闭的 eager P 逐层 Host 接口观察，弱引用、无设备同步             |
| `scripts/kvaf_pd_trace_viewer.html`                        | 单 Trace 概览、请求 ID 双行时序、按层统计和 SVG/PNG 导出                    |
| `vllm_ascend/.../kvaf/pd/observation.py`                   | 被动观察辅助函数，原调用执行一次，原返回值/异常保持                         |
| 同目录 Connector/Scheduler/Sender/Receiver/Runner/Transfer | 最小请求观察入口，observer 默认 None；不修改通用框架或 SDK                  |
| `scripts/benchmark.py`                                     | 额外保存已有 SSE 的服务端响应 ID；不改变请求负载、流式 token 统计或路由     |

P/D 及需要观察的 Proxy 使用同一版本。只复制 scripts 不能获得新增请求观察点，需要同步本批外部组件和示例 Proxy。
在 P/D 的已验证启动环境中加入 `scripts` 到 PYTHONPATH，并选择采样 Connector：

```bash
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
```

在原 `--kv-transfer-config` 中仅将 module path 选择为 `kvaf_pd_transfer_stats_connector`，Connector 名仍是 `PDKVoffloadConnector`。
Worker、图模式、MTP、`source_tp0_only`、并行与原启动参数不变；`diagnostics_requests=0`、`verify_kv=false`。
恢复原 module path 前须先关闭 D 同步组批策略；否则带组批标签的请求不受支持。恢复原 module path 即退出工具接入；插件的 `enabled=false` 或 `sample_rate=0` 也关闭队列、线程与文件。
配置缺失时关闭采集；配置无效时报告停用原因，保留原推理路径。调整配置需要新的采集轮次，不提供运行中热更新。

## 3. 配置与预算

配置路径为 `kvaf_pd_performance.py` 顶部 `CONFIG_PATH`，默认与该模块同目录。
不读取业务 additional_config，不新增环境变量或原生 CLI。完整字段、默认值与约束见 [设计 3.3 节](DESIGN.md#33-可配置采集契约)。

128K 长输入的短窗口采集起始配置如下。保存到 **P 的 `scripts/kvaf_pd_performance.json`**；D 使用同一配置，但将 `layer_compute` 改成 `false`。这是实验建议值，不更改随仓默认配置，也不保证任意负载无丢样。

```json
{
  "enabled": true,
  "sample_rate": 1.0,
  "sample_seed": 0,
  "detail_level": "layer",
  "layer_compute": true,
  "buffer": {
    "max_events": 4096,
    "max_bytes": 67108864,
    "overflow_policy": "drop_new"
  },
  "writer": {
    "enabled": true,
    "output_dir": "/home/c00612283/pd-perf/run02",
    "batch_events": 256,
    "flush_interval_ms": 1000,
    "file_buffer_bytes": 1048576,
    "max_file_bytes": 67108864,
    "max_total_bytes": 524288000
  }
}
```

| 参数                             | 本例含义                                                                 |
| -------------------------------- | ------------------------------------------------------------------------ |
| `enabled`                        | 采集总开关，与同步 Decode 开关独立                                       |
| `sample_rate`                    | 1.0 为全采样，0.1 为约 10%；P/D 保持一致                                 |
| `sample_seed`                    | 确定性采样种子，不是预热次数；两侧保持一致                               |
| `detail_level`                   | `layer` 包含逐层传输和请求阶段                                           |
| `layer_compute`                  | P eager 下观察逐层 Host forward；D 保持 false；不是设备计时              |
| `decode_admission`               | 默认 false。打开时单独采集 D 侧所有远程 Prefill 请求的准入摘要             |
| `buffer.max_events/max_bytes`    | 每进程事件数上限 4096、缓冲预算 64 MiB，实际同时受身份预算约束           |
| `overflow_policy`                | `drop_new` 丢弃新样本，不在这里填写路径                                  |
| `writer.output_dir`              | 使用绝对路径；可固定复用，两侧分别写本机文件；分析必须关联本轮客户端结果 |
| `batch_events/flush_interval_ms` | 后台批量写盘 256 条、刷新间隔 1000 ms                                    |
| `file_buffer_bytes`              | 文件缓冲 1 MiB                                                           |
| `max_file_bytes/max_total_bytes` | 单文件 64 MiB、每进程日志总上限 500 MiB；8 个写盘进程约 3.91 GiB         |

修改配置后重启对应服务；没有热更新。服务不重启时，后续 benchmark 可复用同一采集目录，分析按本轮客户端结果隔离请求，不删除或截断服务正在写入的文件。采集预算仍按进程累计，不会因客户端新一轮开始而重置；日志预算耗尽后需结束实验并重新启动采集，不能假定新请求已被记录。先小批采集，检查有效 N、丢样和预算耗尽，再扩大负载。采集关闭不等于同步组批关闭。

P/D/Proxy 使用一致的采样比例、seed 和档位。采样键只使用原外部请求 ID，不能用 TP 本地 alias 或独立随机 generation。
长期观测调低 sample_rate；默认 10% 是配置建议，未经实机 A/B，不保证足够尾延迟样本或可接受开销。

| 档位     | 本批采集内容                                                                                                                                      |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `stage`  | 请求绑定、D 门控/首 Host Decode、共享计算 batch、metaserver/绑定回调及 P 控制外层；不生成逐层 eligible、生产等待和 D SDK 细节，不输出四组核心样本 |
| `layer`  | 增加层/chunk/贡献者、发送排队、生产等待、eligible、D plan/seed、Pull 与原完成里程碑；足够归集四组指标                                             |
| `detail` | 再增加 Runtime 锁、compute dependency、SDK Prepare/Submit/Wait/Commit/Publish、READ/恢复及非终态 status 调用                                      |

Host 阶段均有成本；高档不承诺能观察 SDK/设备内部 kernel。
固定槽按每条 16 KiB 保守计费，预算一半供待处理事件、一半供请求/job/在途阶段身份；同时受数量限制。
P 在途身份预算再由原 RPC job 和请求阶段状态分配，因此较小预算可能无法覆盖高并发；超限丢样或停采，绝不扩大预算或反压推理。
`buffer.max_bytes` 至少 32768；单文件至少 131072 字节；总容量不小于单文件。
预算不是整个 Python RSS 上限，后台在途记录、I/O 缓冲和静态元数据另有有界开销。

按 79 层、多 chunk、多 TP 和路径采集会产生大量事件。建议先短窗口/低采样率运行，再看有效 N、丢样和文件量调整预算。
采集预算是每进程预算，整机还要乘实际进程数。全采样 `detail` 不适合作为未经测量的长期默认值。
`writer.enabled=false` 仅保留有界内存和退出计数，不隐式落盘，独立分析脚本无文件可读。

### D 端首 Token 长尾诊断

在 D 侧使用第 2 节的采集 Connector。在 `scripts/kvaf_pd_performance.json` 顶层增加 `"decode_admission": true`，
保留 `enabled=true`、`writer.enabled=true`、`sample_rate>0`，重启 D。关闭该项并重启 D 即可回退。
P、Proxy、模型和并发配置无需调整。默认预算下每个 D 调度器最多跟踪 256 个尚未释放的准入身份，
与常规请求观察各占一半在途状态预算。该模式至少需要 `max_events=2` 和 `max_bytes=65536`。

在 D 节点的同一终端，预热结束后、正式发压前记下时间。压测结束后等待一次写盘周期，再读取本轮记录。

```bash
start=$(date +%s.%N)
# 在压测端执行本轮负载并等待其结束
end=$(date +%s.%N)
sleep 6  # 默认 flush_interval_ms=5000
python3 scripts/kvaf_pd_transfer_stats.py admission ./pd-perf --since "$start" --until "$end" --top 15
```

使用实际的 `writer.output_dir`。时间窗按 D 入队墙钟左闭右开，也可传入本地 ISO 时间。
省略时间窗会纳入所选目录的所有轮次和预热请求。先核对各 DP 的 `selected`、`dropped`、`errors`、
`unwritten`、`admission_pending`、`cancelled` 和总 N。未派发的请求不进入耗时分布。
采集按 generation 关联，HTTP 重试只计首次派发。常规 `summary` 和 `export-trace` 仍只处理原采样集合。

| 列或指标 | 口径 |
| --- | --- |
| `Frontend` | vLLM 的 `arrival_time` 到 `on_new_request` 的墙钟估算。起点通常在请求渲染阶段，无法覆盖完整 HTTP 接入，时钟无效时留空 |
| `FirstAttempt` | 入队到调度器第一次选中该请求检查。排在其他请求之后也可能使此值增大 |
| `PDWait`、`PDReject` | Connector 因 `_pd_requests` 达到上限而延迟准入的观测区间及拒绝次数 |
| `BlockWait`、`BlockFail` | `allocate_slots()` 返回 None 后的观测区间及失败次数 |
| `Bound` | 入队到 D 端接收块绑定完成，含上述等待 |
| `Dispatch` | 绑定完成到首个 metaserver HTTP 任务进入执行，包含提交前准备和线程池排队，截止于 HTTP 请求发起前 |
| `Total` | 同一 D 进程的入队到派发，等于 `Bound + Dispatch`。排名按此列降序。客户端 TTFT 还包括其他阶段 |

拒绝区间从首次观察到拒绝持续到下一次不同决策或准入，含再次调度前的间隔。不能当作分配函数耗时，也不能再与 `Bound` 相加。
`Reason` 仅列首个观察到的阻塞原因。资源快照中 `FirstState` 对应首次阻塞，`AdmittedState` 对应块分配成功、登记本请求之前。
`MAX_NUM_SEQS`、`TOKEN_BUDGET`、`INPUT_BUDGET` 只记录原生等待队列队首遇到的整轮限制。
`PD_LIMIT` 是 Connector 持有请求数上限，包含等待远端 KV 的请求，不能只看 Running 数量。
`ALLOCATE_SLOTS_NONE` 需结合 free、reserved、watermark 和最终分配的 `AllocatedBlocks` 判断。
后者统计所有已绑定组的表项，不能反推失败那次分配器内部的精确需求或具体失败分支。

原生 Connector 的分配回调只能看到成功。为采集失败和首次尝试，Ascend 同步及异步 RecomputeScheduler 在原判定处提供可选观察点，
不重试分配、不改变队列顺序。其他调度器仍可记录入队、绑定和派发，不能观测的决策以 `unknown`、`-` 或 `UNAVAILABLE` 表示。
输出不含 KV 地址、请求正文或设备数据，使用原有有界异步写盘队列。丢样时仅用于诊断，不能视作完整 P99。

### 3.1 同步 Decode 的容量与启动参数

本例 P/Proxy=`141.62.38.12`、D=`141.62.38.24`，D 为 DP8/TP1/EP8。P 拓扑以实际启动参数为准，不由 benchmark 的 D 元数据推断。
P/D 保留 `PDKVWorker`、原生传输角色和其余已验证参数；按第 2 节设置 `PYTHONPATH` 与 `kvaf_pd_transfer_stats_connector`。
P 的 `kvaf_config.enabled=false`、`kv_role=kv_producer`；D 的 `kvaf_config.enabled=true`、`kv_role=kv_consumer`。
P 为获得逐层计算证据保留已验证 eager 配置，D 可沿用已验证的 `FULL_DECODE_ONLY`；不要为查看器改变业务图模式。

在 **Proxy 节点**编辑 `scripts/kvaf_pd_decode_batch.json` 为 `{"enabled": true}`。先启动 D，再启动 Proxy。使用仓库 D 启动脚本，或按[同步 Decode 说明](DECODE_BATCH.md)给自定义 D 命令添加容量查询 middleware。Proxy 从 D 获取 DP/批容量，benchmark 自动发现同步模式。

D 启动脚本对应参数：

```bash
--max-model-len 131072 \
--max-num-seqs 4 \
--max-num-batched-tokens 4096 \
--gpu-memory-utilization 0.90 \
```

| 参数                            | 作用                                                                         |
| ------------------------------- | ---------------------------------------------------------------------------- |
| `--max-num-seqs 4`              | 每个 D DP 实例的调度请求数上限；不会自动增加 KV 容量                         |
| `--max-num-batched-tokens 4096` | 每个 DP 实例单轮所有请求合计的 token 预算，不是单请求长度；影响试运行/工作区 |
| `--gpu-memory-utilization 0.90` | 引擎 HBM 使用预算比例，不是 KV 占比，也不是内存释放开关                      |
| `--levels 4`                    | 本轮每个 D rank 目标 4 请求，DP8 总计 32；TP1 时等价于每卡 4                 |

D 的 token 预算至少覆盖 `max_batch_size × (num_speculative_tokens + 1)`；本例 MTP 3、batch 4 的该项需求为 16，但不能据此断言所有必要运行路径只需 16 token。
必须检查启动日志的 `logical_blocks`、`Maximum concurrency` 及运行时实际 batch；准入容量不足时，全组等待可能形成循环等待。
K DDR 承载 Target 主 KV，HBM 中仍有 Hot/尾块、Indexer/MTP 和运行工作区；不能用 DDR 大小代替本地准入容量。
P 不需要开启组批开关，也不必跟随 D 把 `max-num-seqs` 改成 4。P 的每个 DP rank 实际分配由 P 路由/调度决定。
完整协议与限制见 [同步 Decode 组批说明](DECODE_BATCH.md)。

### 3.2 启动 Proxy、发送请求与核验

K 服务就绪后启动 D、P，再启动一个 Proxy。共享 K 服务端口的部署先准备初始化协调器。
在 P/Proxy 容器执行，日志写文件，避免后续无法取得终端历史：

```bash
cd /home/c00612283/vllm-ascend-v0.30.0rc2
mkdir -p pd-logs/proxy

KVAF_PD_PYTHON=/usr/local/python3.12.13/bin/python3 \
bash scripts/kvaf_pd_proxy.sh \
  --host 141.62.38.12 --port 8000 \
  --prefiller-hosts 141.62.38.12 --prefiller-ports 8100 \
  --decoder-hosts 141.62.38.24 --decoder-ports 8200 \
  2>&1 | tee "pd-logs/proxy/$(date +%Y%m%d_%H%M%S).log"
```

P/D 采集不要求额外采集 Proxy。若需要 Proxy 阶段事件，使用同一解释器启动 `scripts/kvaf_pd_performance_proxy.py` 替代上述 shell 入口，参数相同；不要额外启动第二个 Proxy。

另开终端确认 P/D 健康及 Proxy **实际运行**的配置：

```bash
curl --fail --noproxy '*' --max-time 5 http://141.62.38.12:8100/health
curl --fail --noproxy '*' --max-time 5 http://141.62.38.24:8200/health
curl --fail --noproxy '*' --max-time 5 http://141.62.38.12:8000/v1/kvaf-decode-batch
```

最后一项应包含 `enabled=true`、`dp_size=8`、`max_batch_size=4`。磁盘 JSON 正确不代表旧进程已重新加载。
benchmark 是标准库 HTTP 客户端，建议在 P 容器新终端执行，也可在能访问两个地址且具备同版本脚本的客户端执行，不需要 NPU。
首次将下面的 `--levels 4` 改为 `--levels 1`，8 请求全部完成后，再测试每卡目标 4、共 32 请求：

```bash
cd /home/c00612283/vllm-ascend-v0.30.0rc2

python3 scripts/benchmark.py \
  --pd-proxy \
  --levels 4 \
  --base-url http://141.62.38.12:8000 \
  --model glm --ignore-env-proxy \
  --input-tokens 130947 --output-tokens 125 \
  --warmup-rounds 0 \
  --request-timeout 7200 \
  --result-dir /home/c00612283/pd-benchmark/sync-run04
```

| 压测参数                                      | 含义                                                                   |
| --------------------------------------------- | ---------------------------------------------------------------------- |
| `--pd-proxy`                                  | 全部生成请求经 Proxy，metadata 后端只提供模型/分词信息                 |
| `--input-tokens/--output-tokens`              | 本例输入加目标输出为 131072，不可超过服务上下文上限                    |
| `--warmup-rounds 0`                           | 不额外预热，适合先定位和比较同条件基线                                 |
| `--warmup-rounds 2 --warmup-batch-size 1`     | 可替换上项，先发两轮各 8 请求，分析默认排除预热                        |
| `--request-timeout 7200`                      | 大于本例组批超时 3600 秒，并为后续计算留时间                           |
| `--result-dir`                                | 固定写在客户端执行位置；同目录下 `live.json` 和 `result.json` 每轮覆盖 |

同一个 `--result-dir` 不再自动建立时间戳子目录，直接覆盖 `live.json` 和 `result.json`。启动新一轮时两者先写入本轮 `run_id`、`started_at_ns` 和 running 状态，结束后写最终状态；预检失败也不会展示旧轮成功结果。结果原子替换，写盘失败保留上一次完整文件，不产生半截 JSON。目录内其他文件和旧版时间戳归档不自动删除；要保留某轮结果，请提前复制结果文件或换一个结果目录。
同一结果目录使用 `.benchmark.lock` 防止两个 benchmark 并发覆盖；进程退出后锁释放，锁文件保留是正常现象，不要手工删除活动锁。若要并行实验，分别指定结果目录。

不需要修改 benchmark 源文件。`--levels 4`、无预热时产生 32 个 P Prefill 和 32 个 D Decode 请求；两轮各 8 请求预热则累计 48 个请求走完整 PD 流程，正式统计仍是 32 个。
同步模式会延迟 D 的放行，TTFT/E2E 包含该等待；TPOT/TPS 仍来自真实 token ID/到达时间。
公共窗口 TPS 为整组 token/s，不是每卡吞吐或全程吞吐；单轮 TPS 样本不提供 P90/P99。

`Measuring`/`Warmup` 的 `0` 和 `live.json` 空结果是实时状态，不能直接称为失败。128K Prefill 可能耗时数分钟；比较客户端 token/完成数、P 队列、D 的 capacity/deferred 和 Proxy 记录，不能只看 HTTP 200 或 NPU 100%。
`KVAF_DECODE_BATCH_RELEASE` 表示 rank 获得放行，不是设备同时开始的证明；`request released` 可能是完成、取消或失败清理，不是成功判据。
实验反馈中，128K 总长、每卡目标 1 的 8 请求已报告 8/8 成功；这不代表每卡 4/16 的容量、精度或采集开销也已验收。

活动轮次中关闭 Proxy 会丢失组状态，重启不能接续旧组。应结束旧 benchmark、清理受影响的 D 状态并确认 P 旧请求结束，再开始新轮次；不要重复叠加发送。
关闭同步策略时，将 Proxy 的组批 `enabled` 改为 `false` 并重启 Proxy。关闭被动采集则在两侧性能 JSON 设置 `enabled=false` 后重启。

## 4. 服务环境内分析与导出

在服务容器/服务器另开终端运行独立短期分析进程，不导入 NPU/SDK，不给推理添加分析回调或分析 API。
完成本轮请求后，在 P 容器集中 P/D 文件。采集路径可沿用上轮，无需为每个 benchmark 改服务配置：传入本轮 `--client-records` 后，按精确请求 ID/代次限定分析集合，自动排除没有本轮选中请求的旧实例；当前部署的 `_dp0` 等 P 分片可共同统计。相同请求身份跨实例或代次有歧义时仍报错，不按文件时间猜测。
下例采集路径 `run02` 必须替换成两侧配置中实际的 `writer.output_dir`，不能因为 benchmark 结果目录名称变了就假定服务端路径也改变。复制过程应在本轮请求结束并等待后台刷新后进行；原始历史仍计入输入扫描预算。

```bash
cd /home/c00612283/vllm-ascend-v0.30.0rc2
mkdir -p /home/c00612283/capture-run02/{p,d}

cp -a /home/c00612283/pd-perf/run02/. /home/c00612283/capture-run02/p/
scp -r root@141.62.38.24:/home/c00612283/pd-perf/run02/. \
  /home/c00612283/capture-run02/d/

# 替换为本轮 benchmark 末尾打印的真实结果路径。
CLIENT_RESULT=/home/c00612283/pd-benchmark/sync-run04/result.json
test -f "$CLIENT_RESULT"

python3 scripts/kvaf_pd_transfer_stats.py summary \
  /home/c00612283/capture-run02/p /home/c00612283/capture-run02/d \
  --client-records "$CLIENT_RESULT" \
  --max-records 10000000 --max-input-bytes 4294967296

# 整组轻量概览：保留请求矩阵及统计，不携带原始时序。
python3 scripts/kvaf_pd_transfer_stats.py export-trace \
  /home/c00612283/capture-run02/p /home/c00612283/capture-run02/d \
  --client-records "$CLIENT_RESULT" \
  --max-records 10000000 --max-input-bytes 4294967296 \
  --trace-detail stages --overwrite \
  --output /home/c00612283/capture-run02/overview.trace.json

# 从概览请求表复制完整 ID；保留整组统计，仅携带该请求时序。
python3 scripts/kvaf_pd_transfer_stats.py export-trace \
  /home/c00612283/capture-run02/p /home/c00612283/capture-run02/d \
  --client-records "$CLIENT_RESULT" \
  --max-records 10000000 --max-input-bytes 4294967296 \
  --trace-detail full --timeline-request-id '替换为完整请求ID' --overwrite \
  --output /home/c00612283/capture-run02/request.trace.json
```

仅开启 Proxy 阶段采集时，额外集中其文件并作为第三个输入目录；原 Proxy 的访问日志不能替代事件文件。
`scp` 首次主机指纹应从目标主机核验，不关闭主机身份校验。P 单侧文件也能分析局部阶段，但缺少的 D/客户端证据保留未知。
将新 Trace 与同版本 `scripts/kvaf_pd_trace_viewer.html` 复制到 Windows，在 Chrome/Edge 打开 HTML 后选择 Trace，无需网络或服务端绘图。
首页查看 TTFT/TPOT/TPS、负载与阶段统计，请求表点击 ID 联动计算/传输双行时序；轻量文件缺少原始时序时使用上面的定向 full 文件。查看器操作见第 5 节。

输入不能混合不同实验的 P engine。允许同 host/boot、同部署标识下的 `_dp0`、`_dp1` 等兄弟 engine：后缀必须与 `dp_rank` 一致，DP/TP 拓扑和层集合一致，同一请求/代次只能属于一个 P engine。不能为了通过校验删除后缀或伪造采集头；筛选来源应以共同部署标识分组，不把正常 DP 分片当成多次重启。读 schema 1 旧文件、schema 2 和本批 schema 3；原无子命令分析与 compare 仍保持旧用法。
提供 `--client-records` 时，分析仅包含该文件关联的请求（再应用正式/预热、输入长度与请求 ID 筛选），不把其他已标记 measure 的旧请求计入。显式空结果或没有匹配时不会回退统计历史请求；缺少有效证据仍显示 INCOMPLETE。缺少客户端文件时没有自动选择最新实验的依据，混合旧部署仍拒绝。
正式性能分析使用 `summary` / `export-trace`；旧版无子命令流程仅兼容历史原始统计，不提供请求用途筛选。
多个输入长度需 `--input-tokens`，可重复 `--request-id` 精确选原生外部请求 ID。终端显示四组、阶段分布、客户端可得 E2E/TTFT 和完整性。
未导入客户端证据就显示 E2E 未知；不以第一个服务事件为请求发送，也不把传输累计当作 E2E。

默认输入字节上限 256 MiB、记录及展开事件上限各 100000、Trace 上限 256 MiB，可用
`--max-input-bytes`、`--max-records`、`--max-trace-bytes` 显式调整；不是分析进程 RSS 限额。
客户端文件也计入输入预算。超预算明确拒绝，不静默截断或拆成多个 Trace。Trace 默认不覆盖已有输出；传入 `--overwrite` 后，成功导出才原子替换，失败保留旧 Trace，且拒绝覆盖客户端记录或原始采集文件。
快照只读最后完整 checkpoint，不强制业务线程 flush；相同副本去重，缺失分片、冲突副本或损坏完整记录明确报错。

原 begin 已提交而 end 未提交的事件显示为“未结束”的起点，持续时间未知，不用当前时间补造结束。
已知丢样/故障来源的核心样本排除，失败/取消/未完成另计。原路径成功恢复的错误调用保留为诊断事件，不等同于请求推理失败。
`LOCAL_ONLY`/返回 0 表示局部分析成功，不代表完整 E2E、精度或性能验收；已知不完整证据显示 `INCOMPLETE`/返回 2，仍可导出诊断 Trace。

### 4.1 现有客户端记录

可直接导入新版 benchmark 的 `result.json`。新增字段 `response_id`、`response_id_consistent`、`endpoint` 和
`completion_prompt_index` 来自实际响应及现有单 prompt 请求结构。
Proxy 会生成自己的请求 ID；只按仓库实际 `/v1/completions` 子请求规则 `response_id-prompt_index`，与观察到的原生 ID 精确匹配。
若多个候选都匹配、服务 ID 不一致、generation 有歧义或 ID 不存在，就不产生匹配样本；不剥离任意前后缀、不按时间接近配对。
已有旧压测结果缺少服务端 ID 时，只有其原始 request_id 恰好等于真实原生 ID 才能关联，不假定一定可用。

其他发送工具可导出以下 JSONL（示意，数值不代表实测）：

```json
{
  "external_request_id": "实际原生外部ID",
  "generation": "实际代次",
  "request_phase": "measure",
  "clock_domain": "client-run-1",
  "sent_ns": 1000000,
  "first_output_ns": 2000000,
  "completed_ns": 4000000,
  "status": "ok",
  "output_tokens": 125
}
```

也接受 `request`/`request_id`、`start_ns`/`first_ns`/`end_ns`、`completion_tokens` 别名。
generation 省略时，只有这个精确原生 ID 在输入中存在唯一代次才补齐；重复请求/代次拒绝，重试需先由发送工具明确归并。
时间必须来自同一客户端单调时钟，成功状态才进入 E2E/TTFT 分布，输出数未知保持 null。
同一 benchmark 文件共享其客户端时间域；通用记录未声明 clock_domain 时每条隔离，绝不假定可共轴。
客户端时间不与 P/D Host 时间裸减，即使已经精确关联到同一请求。

### 4.1.1 只统计正式请求

发送端通过结果中的 `request_phase` 明确标记 `measure`、`warmup` 或 `profile`。
默认 HTTP 请求格式保持原状；显式开启 `--tag-request-phase` 才新增 `X-KVAF-Request-Phase` 头。
缺失标签为 `unknown`，不能根据第几条请求、名称里的 warm/probe、输入长度或耗时推断。
新版 benchmark 自动给 APC 预热和探针标记 `warmup`，profiling 标记 `profile`；一般阶梯默认 `measure`。
另提供 `--warmup-rounds`、`--warmup-batch-size` 请求预热，默认 0 轮；全部预热返回后才进入正式波次。
用 `--request-phase warmup` 可把整次普通阶梯声明为请求预热。具体命令见 [压测说明](../../scripts/README_benchmark.md#请求预热与正式测试)。

分析端默认 `--request-phase measure`，先按精确 ID/代次关联用途，再识别输入长度并计算四组 t1/t2、阶段分布、
客户端 E2E/TTFT、实际 batch 与请求矩阵。Trace 的事件、membership、统计和图表使用同一筛选集合。
预热的错误、取消和不同输入长度不会作为正式性能样本；采集来源本身的丢样/故障仍保留全局完整性约束。
Proxy 会保存入站头的标签，不改变生成请求 ID 的规则，也不向 P/D 的业务 KV 协议加入未知字段。
仅有 P/D 文件时需提供带标签的客户端结果；Proxy 和客户端对同一 ID/代次的标签冲突会明确报错，不自动选一方。

终端和 Trace 保存用途计数、正式选择数、排除数及无法关联的客户端记录数。浏览器标明“仅正式请求”。
只有预热或未知请求时，正式有效 N 为 0、状态为 INCOMPLETE/返回 2，不自动把剩余请求当作正式请求。
诊断用途可显式选择 `--request-phase warmup|profile|unknown|all`，页面会标为诊断；此时不宣称结果为正式测试统计。
旧 benchmark 文件即使存放在 levels 中，没有明确用途标签也不自动认定正式。需重新发送带标签请求，或提供经核实的用途清单。

其他发送工具可在 Proxy 请求头设置 `X-KVAF-Request-Phase: measure` / `warmup`，或通过 `--client-records` 提供 JSONL：

```json
{"external_request_id":"实际正式请求ID","generation":"实际代次","request_phase":"measure"}
{"external_request_id":"实际预热请求ID","generation":"实际代次","request_phase":"warmup"}
```

仅用途清单不需要伪造时间戳，仍可筛选服务端统计；缺少客户端计时就保持 E2E/TTFT 未知。
需要 E2E 时补入第 4.1 节的真实时间字段。每个请求/代次只提供一条已核实客户端记录。
原始采集仍可能保留预热事件，受相同缓冲/写盘预算约束；默认统计和导出排除它们。
正式请求与预热共用的 batch 只保留正式 membership，但保留实际 batch 大小与完整共享跨度，不按人数拆分计算耗时。
Scheduler 的用途筛选 batch 统计来自所选请求关联的 D_SCHEDULED 事件，不拿整个窗口的直方图冒充正式统计。

这里的请求预热是真实 HTTP 生成请求，与实例初始化/dummy forward 不同；没有恢复任何实例阶段计时需求。

### 4.1.2 关闭采集的路径

使用原 Connector/Proxy 入口，或采集 JSON 的 `enabled=false`、`sample_rate=0` 时，不创建 observer、采集队列、采集后台线程和文件。
请求/逐层路径的 observer 为 None 时直接执行原操作，跳过采集计时、序列化、元数据复制和所有采集回调。
Proxy 关闭时不读取用途头，也不增加任何请求、重试、同步或 SDK 操作。
benchmark 的客户端 HTTP 压测指标是原有能力，与服务采集开关独立；新增用途标签只写客户端结果，默认不改变请求头。
仍有少量关闭条件判断，不宣称未经实机 A/B 证明的绝对零开销；原逻辑、设备操作与性能影响分别验证。
`writer.enabled=false` 仅关闭写盘，仍有内存采集，不能作为关闭采集使用；配置按轮固定，修改 JSON 不会热切换已运行的 observer。
独立的同步 Decode 组批开关若仍开启，仍会执行其主动等待及控制通信；要恢复普通调度性能，应同时关闭组批开关。采集关闭不等于撤销显式选择的压测策略。

### 4.2 可选 Proxy 采集

原 `scripts/kvaf_pd_proxy.sh` 保持不变。需要 Proxy 细分阶段时，选择下列工具入口，参数沿用原脚本：

```bash
cd /home/c00612283/vllm-ascend-v0.30.0rc2
/usr/local/python3.12.13/bin/python3 scripts/kvaf_pd_performance_proxy.py \
  --host 141.62.38.12 --port 8000 \
  --prefiller-hosts 141.62.38.12 --prefiller-ports 8100 \
  --decoder-hosts 141.62.38.24 --decoder-ports 8200
```

路径/IP 换为实际值；同一个 JSON 中 `enabled=true` 才采集。入口与原 shell 一样移除 HTTP(S)/ALL 环境代理，防止后端连接被转发。
恢复原 Proxy 入口或关闭 JSON 即停用。没有新增 Proxy 原生参数或环境变量。

| Proxy 指标                  | 本批语义                                                                                                    |
| --------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `Proxy.route_and_prepare`   | 原 handler 入口至 D 选择完成，包含原正文处理、UUID 锁和路由准备；不包含 socket/ASGI 进入 handler 之前的等待 |
| `Proxy.dispatch_wait`       | D 选择完成至首次 D HTTP 派发；重试导致起点/终点不唯一时不补造单一跨度                                       |
| `Proxy.metaserver_gather`   | 原 metaserver 锁/同批元数据汇合等待，到获得原 P task 为止；不将随后等待 P 返回的时间混在该值中              |
| `Proxy.prefill_task_queue`  | 原 create_task 至任务实际开始；重复/重算无法唯一配对时不推断                                                |
| `Proxy.handler_to_prefill_dispatch` | 原 completion handler 入口至首次 P HTTP 派发，包含 D 元数据回调前的等待 |
| `Proxy.prefill_http`        | 原 P HTTP 调用及处理，失败尝试还可能包含原重试退避；不是纯网络或纯 P 计算                                   |
| `Proxy.decoder_http_stream` | 原 D HTTP 响应流；包含后端等待、网络和原消费者背压，不能当作纯 D 计算                                       |

`PROXY_FIRST_BODY_CHUNK` 是原 HTTP 响应首个 body chunk，可能是控制内容，不标为首 token/TTFT。
`PROXY_STREAM_CLOSED` 表示原流及请求清理已走到对应位置，不证明客户端收到完整输出。
客户端完成仍使用发送工具证据；连接池内部排队和 handler 之前的服务器等待保持未知。

Proxy 早期尚未获得 KVAF generation 时，只保存原 API 子请求 ID。离线仅在该 ID 对应唯一已观察代次时补齐。
代次缺失/有歧义时显示 `unresolved`，保留 Proxy 本地证据，不加入跨端确定关系或作为客户端自动匹配依据。
批量 prompt 的公共 HTTP span 仅存一份，membership 只关联原来属于该批的采样请求。
Proxy 的 batch_size 是原 API 子请求数，不代表 D 每卡实际 batch。

### 4.3 TTFT 排队定位

P 继续使用 `kvaf_pd_transfer_stats_connector`，保留 vLLM 默认调度统计（省略 `--disable-log-stats`）。Proxy 使用第 4.2 节的采集入口。P、D 和 Proxy 使用相同的 `sample_rate`、`sample_seed`。Proxy 与 P 在同一容器时可共用 `writer.output_dir`，汇总命令传入一次该目录即可。采集配置在进程启动时加载。

| 指标 | 单请求计时边界 |
| --- | --- |
| `Proxy.handler_to_prefill_dispatch` | Proxy completion handler 入口到首次发起 P HTTP 调用。包含等待 D 元数据的时间。 |
| `P.prefill_queue_wait` | 本地 vLLM Scheduler 的原生 `QUEUED` 到首次 `SCHEDULED`。 |
| `P.first_schedule_to_final_kv_ready` | P 首次 `SCHEDULED` 到同一个 P 引擎上所有传输 TP Rank 的最后一个末段分层生产就绪点。需要 `detail_level=layer` 或 `detail`。 |

运行原 `summary --client-records` 命令，传入 P、D 和已采集的 Proxy 文件。终端的 `P DP rank timing` 行分 P DP Rank 展示均值、P90、P99 和有效请求数。末段就绪使用业务已有的生产同步返回点，包含 Host 等待及实际调度间隔；如原生跳过 MTP，则包含该路径的完成门控。这个指标与发送等待等已有区间可能重叠。缺首调度或任一所需 TP/层的末段记录时，该请求的末段指标缺失。

## 5. 单 Trace 与 Windows 查看

当前界面只保留概览、请求矩阵/联动时序、按层传输核验三层。删除独立的阶段分布柱状图、旧多行时间轴及关联图，不重复展示同一请求。内部 Trace 字段保留 t1/t2 兼容旧数据，主界面只用 P→D KV 传输（D2D）、P→K DDR KV 传输（D2H）。

### 5.1 查看已有采集

按 [第 4 节](#4-服务环境内分析与导出) 导出整组概览和指定请求的时序。可重复指定 `--timeline-request-id`，只影响嵌入的原始事件。`--request-id` 会筛选分析集合并重算统计。采集不完整时，分析命令可在写出文件后返回状态 2。

将新 Trace 和新版 `scripts/kvaf_pd_trace_viewer.html` 复制到 Windows，Chrome/Edge 打开 HTML 后选择 Trace。无需服务端绘图页面、Python、SDK 或网络连接。

### 5.2 新采集：可选的 P 逐层计算接口观察

要看 P 下一层计算与 KV 传输的时间关系，需要重新采集逐层计算。**默认不开启**，已可跑通的原业务配置不必为了查看旧数据而修改。
在 P 的 `scripts/kvaf_pd_performance.json` 中修改对应字段，缓冲/写盘等其他字段保持原值：

```json
{
  "enabled": true,
  "sample_rate": 1.0,
  "detail_level": "layer",
  "layer_compute": true
}
```

这段只说明需要修改的字段，不是完整配置替换。写盘使用已确认的绝对路径，例如 `/home/c00612283/pd-perf/run01`；可固定复用；提供本轮客户端结果来隔离分析。
D 可保持 `layer_compute=false`，但仍需开启原请求/接收观察。逐层 hook 按当前 GLM 的 `.self_attn.` 所属 Target block 匹配，未匹配时 `hooked_layers=0`，不假定任意模型都具备逐层证据。
P 保留已经验证的 eager 启动配置，不为了观察强制改变原图模式；非 eager P 不安装逐层 hook，checkpoint 明确报告 `hooked_layers=0`。
重启 P 后，在正常真实请求中记录各 Target block 的 Host `forward`；初始化/dummy、未绑定请求、未采样请求不产生逐层计算样本。原模型只调用一次，hook 不改参数、输出、异常，不同步设备、不读取 Tensor，不持有 KV/SDK 所有权。
新开关关闭或零采样率时不安装 hook；关闭路径沿用原模型执行。开启会增加 Host 回调和标量事件量，受既有缓冲/文件预算限制；超限丢样/停采不反压业务。长输入、高 batch 先小规模采集检查质量，再按实际磁盘/内存设置预算。

这是 **Host 调用时序，不是 NPU kernel/DMA Profiler**。如果目标是量化真正设备掩盖率，还需可靠的设备时间证据；本次不会增加采样专用设备同步来补齐它。

### 5.3 页面操作与统计口径

- 首行：TTFT、请求 TPOT、E2E 的 Mean/P90/P99/有效样本数，以及 TPS（token/s）。TPS 来自整组公共输出窗口，每个同负载完整有效轮次为样本；单轮不显示 P90/P99，混合负载不平均，缺公共窗口时保留原因。
- 测试背景：P/D DP/TP/EP、模型、输入/目标及实际输出、目标并发、已关联客户端请求峰值、D 目标/实际 batch。EP 按配置 TP×DP 记录，旧字段未知不推断；实际 batch 取 D 调度记录，不能用并发÷DP 代替。
- 四阶段概要：准备/交互、P 计算/发送准备、Connector/KV 传输、D 接收/开始解码。始终显示四段，短区间最小宽度且注明不完全按比例，缺失占位。主值分别是 D 绑定回调、P 计算/等待并集、P 控制调用并集、D 门控至首轮 Host Decode 等待，均不是纯设备计时，不能相加成 E2E。
- 请求矩阵：每行一个精确 ID/代次，各列为阶段并集；表尾纵向求整组 Mean/P90/P99/有效样本数。筛选和分页只改变显示，不重算汇总；每页最多 32 行。
- 点击请求 ID：高亮所选行，展开唯一的“请求阶段耗时”双行图。切换请求同步更新图与详情，整组汇总不变。共享 batch 保留完整原跨度，不平摊，也不解释成请求独占。
- 计算行：逐层 `forward`；传输行：队列、生产等待、控制及 P→D/P→K 两条路径。并行事件在行内错层；按实际时间保留间隙/重叠。色块“作用＋接口”，短色块优先接口名；悬停说明作用，点击给出边界、层/chunk 和关联高亮，原始字段折叠。
- 缩放/拖动/Rank/时间域/路径筛选只影响所选请求时序。每次仅展示所选请求、代次、Rank 的一个 Prefill 分段，默认选择起始块最小的已知分段，可用“Prefill 分段”切换。“所有层”显示该分段全部 Target 层计算和通信；选择第 L 层只显示第 L、L+1 层计算和第 L 层通信。路径选择 D2D/D2H 时严格排除其他路径和无路径控制事件；选择所有路径可查看分段内控制事件。MTP 和整段 forward 不混入逐层计算行。未知分段单独标注，不与已知分段混合或推算配对。每窗口最多绘制 2000 个事件，超限明确要求缩小窗口，不修改或截断统计；SVG/PNG 保留请求、时间域、窗口和观察口径。
- 传输核验：Target/MTP 和具体模型层独立选择，从原完整性校验后的层样本重算分布。指定层累计标为“每请求所选层累计”；恢复所有层后回到全部层累计。首页和请求矩阵不随此选择改变。

P→D 内容为 Indexer KV＋尾部主 KV，P→K DDR 内容为主 KV。完整主表仍要求 eligible→ACK 的原证据，兼容旧数据时明确是 Pull RPC 口径，不能把显示出来的 RPC 当作完整主表有效样本。
Host 重叠只匹配同请求/代次、同进程/时间域、同 Target 层类型、同 chunk，分别与 L+1 和后续层计算取交集并集。失败、采集不完整、chunk/层号缺失或下一层未观察时不输出比例。Host 重叠不是设备覆盖率，未覆盖时长不是推理阻塞；实际阻塞只解释已有 Runtime/生产/依赖等待观察点。

### 5.4 兼容性、资源与回退

继续兼容 Trace format 1/2 和 capture schema 1/2/3。旧 Trace 可查看已有统计，缺少矩阵/层摘要时提示从现有采集重导；缺少逐层计算需要新采集，不能把整个 forward 拆造成逐层时间。
查看器限制 256 MiB、100 万原始记录、20 万可绘制事件、1 万阶段/层摘要；矩阵限制 1 万请求、20 万单元。超原始事件预算且有摘要时进入整组统计视图，不建立旧关系图索引。大实验建议定向 full 或轻量导出，不要求把整组统计改成单请求。
关闭新采集只需 P 的 `layer_compute=false` 后重启；`enabled=false` 或 `sample_rate=0` 仍关闭全部采集。同步 Decode 屏障是独立实验策略，关闭步骤见 [组批说明](DECODE_BATCH.md)。

## 6. 验证和未完成项

本地回归覆盖 PD 字节传输与失败恢复、关闭采集、跨实例样本隔离、Trace 原子写入、请求用途筛选和重复压测结果覆盖。查看器的 Linux Chromium 检查覆盖请求 ID 联动、筛选、缩放及 SVG/PNG 导出。

实机验收须比较相同模型、负载、并行度和图设置下的输出、实际调度 batch、TTFT、TPOT、TPS 和采集开销。跨主机比较须具备同步时钟证据。代理排队和设备内部执行若缺少直接打点，按不可用处理。

## 7. 阶段耗时统计原理与打点位置

### 7.1 计时与范围

采集在原调用前后被动读取 `time.perf_counter_ns()`，持续时间为结束减开始；里程碑只记录时间点，不生成虚构持续时间。
统一调用包装见 [observation.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/observation.py) 的 `observed_call`、`ObservedLock`。
原操作只执行一次，保留原返回值及异常；不增加设备同步、READ 或控制 RPC。

Host 调用跨度不等于 NPU kernel 执行时间。异步提交或图执行时，函数返回不一定代表设备计算完成。
只统计真实请求；不包含实例启动、内存池初始化、MR 注册/导入、建链、探测或图捕获耗时。
不同主机未对齐的时钟不直接相减，各阶段可能嵌套或重叠，不能将全部阶段相加当成 E2E。

### 7.2 请求准备与元数据交互

| 阶段/里程碑                  | 起止与含义                                                               | 源码位置                                                                                                   |
| ---------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| `D.block_bind_and_advertise` | 原 `update_state_after_alloc()` 回调开始至返回；不包含此前的物理内存分配 | [可选 Connector](../../scripts/kvaf_pd_transfer_stats_connector.py)，`update_state_after_alloc`            |
| `D.metaserver_transport`     | 原 `_access_metaserver()` 调用前至返回，包含通信及等待                   | 同上，`__init__` 内对象级包装                                                                              |
| `D_REQUEST_BLOCKS_READY`     | D 请求 block 绑定完成的时间点                                            | [scheduler.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/scheduler.py)，`update_state_after_alloc` |
| `D_RECEIVE_SEEDED`           | Receiver 登记真实请求和 generation 的时间点                              | [receiver.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/receiver.py)，`seed`                       |
| `P_REQUEST_BOUND`            | Sender 绑定请求和 generation 的时间点                                    | [sender.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/sender.py)，`bind`                           |

### 7.3 P 计算与发送准备

| 阶段/里程碑             | 起止与含义                                                           | 源码位置                                                                                             |
| ----------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `P.target_host_forward` | 原 `_model_forward()` 调用前至返回；Host 观察跨度                    | [runner.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/runner.py)，`_model_forward`           |
| `P.mtp_host_propose`    | 原 MTP proposal 调用前至返回；Host 观察跨度                          | 同上，`propose_draft_token_ids`                                                                      |
| `P.send_queue_wait`     | `P_SEND_QUEUED` 至 `P_SEND_STARTED`，包含提交、线程池排队和前一 chunk 等待      | [sender.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/sender.py)，`_dispatch`、`_send_layer` |
| `P.production_wait`     | 原 production event 的 `synchronize()` 调用前至返回；不新增同步      | 同上，`_send_layer`                                                                                  |
| `P.source_reuse_wait`   | P 开始下一步前等待上一轮已派发发送任务的 Host 区间，按上一轮请求关联。整步共享区间，与 Pull 可重叠 | 同上，`wait_all` |
| `TRANSFER_ELIGIBLE`     | 路由确定且尚未进入源组操作。Push 允许先 Plan 后等生产事件，此点不保证源数据已就绪 | 同上，`_send_layer`                                                                                  |

使用 `detail` 可进一步拆分长等待。以下区间可能嵌套或重叠，不能直接相加推算 TTFT。

| 采集项 | 观测范围 |
| --- | --- |
| `P.executor_wait` | 从发送排队标记到线程开始处理，含提交前准备。开启 `optimize_push_scheduler` 后也包含等待 Target 的生产 Event 就绪的时间 |
| `P.ready_queue_wait` | 同一 Worker、请求、generation、层与 chunk 的 `P_SOURCE_READY_OBSERVED` 到 `P_EXECUTOR_ENTER`。仅统计先观测到源就绪且里程碑唯一匹配的样本，包含调度及在途窗口等待，与 `P.executor_wait` 重叠 |
| `P.previous_chunk_wait` | 存在同层前一 chunk 时，调用其 Future.result 的主机耗时 |
| `P.source_group_wait` | 进入源组操作至取得使用权，区别于计算侧的源块复用等待 |
| `P.pool_wait.<op>` | 取得连接池额度及检查空闲连接，包含在对应控制调用中，排除新建连接和收发 |
| `connector.push_grant` | 独立授权 RPC。Plan 内已授权时仅在 plan 记录中标记 push_granted |
| `connector.push_write` | 单个计划批次内所有分片的主机写入区间。需要全部成功且任务完成得到确认才计入主表 |
| `P.cpu_join_wait` | 等待并行 CPU Pull Future 返回的剩余时间，可能与传输区间重叠 |
| `P.cpu_deferred` | 启用 `optimize_push_pipeline` 时，从 WRITE 返回（纯 CPU 任务从提交后）到再次调度完成处理的间隔。期间发送线程可处理其他任务，区间可与 CPU Pull、下一层 WRITE 和完成排队重叠。 |

Push 的 P 侧 `detail` 还记录以下主机事件。开关 `optimize_source_reuse` 关闭时也能采集，
便于用同一版本做对照。按同一主机、时钟域、请求和 generation 对齐各 TP，
再在各自 worker 内用 `step_id` 区分轮次。不同 worker 的 `step_id` 不能直接配对。

| 采集项 | 含义 |
| --- | --- |
| `P.execute_entry` | 本轮进入 P runner 的时刻，使用本轮发送元数据中的请求身份。未产生发送元数据的中间 chunk 不创建请求关联。 |
| `P.input_prepare` | 原生 `_prepare_inputs` 的主机调用区间。 |
| `P.dp_sync_wait` | Target 的 `_sync_metadata_across_dp` 调用区间，包含本地打包和解包。原生可跳过集合通信。 |
| `P.bind_metadata` | 绑定本轮 Connector 元数据的主机调用区间，包含 `P_REQUEST_BOUND`。 |
| `P.source_fence` | 本轮请求执行写入保护检查的区间。`reason` 标识触发条件，`pending_reads` 和 `waited_reads` 分别是检查的在途读任务数和选中等待的任务数。 |
| `P.idle_source_wait` | 空调度或 dummy 中的等待，按旧源页所属的采样请求记录。 |

采集文件的 checkpoint 中，`idle_source_skips` 为该 P worker 在有未完成读任务时，
确认本轮无写入而跳过等待的累计次数。它包括未采样轮次。原有 `P.source_reuse_wait`
仍按旧请求记录，可能与 `P.source_fence` 或 `P.idle_source_wait` 对应同一次等待。
区间相互重叠时不要相加。测量期间保持两组采集开销一致，最终性能用关闭采集后的结果验收。

P 和 D 各自使用同一轮的新目录。D 侧 Plan 以请求和 generation 建立 job 映射，后续控制调用按 job 关联。
单独分析 D 不能恢复 P 的 WRITE 证据。旧采集缺失的 WRITE 无法离线补齐。
若摘要提示采集损坏，按 capture、DP、TP 和 drop_reasons 区分队列满、采集锁冲突和状态上限。

### 7.4 t1/t2 路径与 Connector 内部细分

| 指标            | 开始                                     | 结束                                 | 统计含义                                              |
| --------------- | ---------------------------------------- | ------------------------------------ | ----------------------------------------------------- |
| t1：P HBM→D HBM | 对应请求、层、分段的 `TRANSFER_ELIGIBLE` | 该段 NPU Pull 最后有效回执或最后一批 Push WRITE 返回 done | Indexer KV 与 tail 主 KV 路径的允许发起至确认完成跨度 |
| t2：P HBM→K DDR | 同上                                     | 该段 CPU Pull 最后有效完成回执到达 P | 主 KV 到远端 DDR 路径的允许发起至确认完成跨度         |

两者包含控制交互、源组/排队等待、传输及回执等待，不是纯 DMA 时间。
归集见 [performance_report.py](../../scripts/kvaf_pd_performance_report.py) 的 `_normalize`；还要求任务具备有效完成确认，缺失/重复/失败回执和分段不完整的样本不作为成功样本。

| 内部阶段                    | 原操作边界                                                   | 观察端/源码                                                                                        |
| --------------------------- | ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------- |
| P 控制交互                  | plan/pull/complete/status 等原调用前后，含通信及对端处理等待 | P；[ProducerObserver](../../scripts/kvaf_pd_request_observer.py) 及其原 Sender 调用链              |
| `D.control.*`               | 原控制请求处理入口至返回                                     | D；[receiver.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/receiver.py)，`dispatch`        |
| `D.seed_wait`               | 等待请求接收信息的原调用前后                                 | D；同上，`_plan`                                                                                   |
| `D.runtime_lock_wait`       | 开始获取原 Runtime 锁至获得锁                                | D；同上，`_job_operation` 与 `ObservedLock`                                                        |
| `D.compute_dependency_wait` | 原 `wait_compute()` 调用前后                                 | D；同上，接收处理路径                                                                              |
| `D.cpu_prepare`             | 原 `prepare_put()` 调用前后                                  | D；同上，`_cpu_pull`                                                                               |
| `D.cpu_submit`              | 原 `submit_cpu_pull()` 调用前后；提交不等于完成              | D；[transfer.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/transfer.py)，`CpuPullTransfer` |
| `D.cpu_wait`                | 原 `wait_cpu_pull()` 调用前后                                | D；同上                                                                                            |
| `D.cpu_commit`              | 原 `commit_put()` 调用前后                                   | D；同上                                                                                            |
| `D.cpu_publish`             | 原地址发布操作前后                                           | D；同上                                                                                            |
| `D.npu_read`                | 原 `batch_get_raw_addr()` 调用前后并检查返回结果             | D；同上，`NpuPullTransfer`                                                                         |
| `D.npu_recovery`            | 原恢复操作调用前后                                           | D；同上                                                                                            |

完成里程碑分别为 `CPU_PULL_DONE`、`DDR_COMMITTED`、`DDR_PUBLISHED` 和 `HBM_PULL_DONE`，由原返回状态检查成功后记录。
CPU Pull 完成、事务提交、地址发布可读是不同条件，不能互相替代。
K 端没有独立内部打点，当前显示的是 D/P 调用方观察；不声称测得 K 内部执行或纯网络耗时。

### 7.5 D 接收门控与 Decode

| 阶段/里程碑             | 起止与含义                                                                                            |
| ----------------------- | ----------------------------------------------------------------------------------------------------- |
| `RECEIVE_GATE_READY`    | D 请求接收及发布条件满足的时间点                                                                      |
| `D.remote_kv_wait`      | `D_REQUEST_BLOCKS_READY` 至 `RECEIVE_GATE_READY`，表示 D 等待远端 KV 就绪的整体跨度                   |
| `D.gate_to_decode_host` | `RECEIVE_GATE_READY` 至 `D_DECODE_STARTED`，表示 KV 就绪后至首次进入该请求 target Host forward 的等待 |
| `D_DECODE_STARTED`      | 首次包含该就绪请求的 target Host forward 入口；不是设备精确执行起点                                   |
| `D.target_host_forward` | 原 D `_model_forward()` 调用前至返回                                                                  |
| `D.mtp_host_propose`    | 原 D MTP proposal 调用前至返回                                                                        |

接收门控位于 [receiver.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/receiver.py)，Decode 标记由 [request_observer.py](../../scripts/kvaf_pd_request_observer.py) 关联真实请求生成。
计算边界位于 [runner.py](../../vllm_ascend/distributed/kv_transfer/kvaf/pd/runner.py)。派生跨度由分析脚本按唯一且同时间域的里程碑配对，证据缺失或有歧义时不补造。

### 7.6 Proxy 与客户端

需启用第 4.2 节可选入口才能采集 Proxy 内部阶段。打点位于 [原 Proxy 示例](../../examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py)，由 [proxy_observer.py](../../scripts/kvaf_pd_proxy_observer.py) 保存。

| 阶段                        | 起止                                                    |
| --------------------------- | ------------------------------------------------------- |
| `Proxy.route_and_prepare`   | handler 入口至 D 选择完成                               |
| `Proxy.dispatch_wait`       | D 选择完成至首次 D HTTP 派发                            |
| `Proxy.metaserver_gather`   | 原 metaserver 汇合处理跨度，不混入随后等待 P 返回的时间 |
| `Proxy.prefill_task_queue`  | 原 P task 创建至任务实际开始                            |
| `Proxy.prefill_http`        | 原 P HTTP 调用及响应处理；失败尝试可能包含原重试退避    |
| `Proxy.decoder_http_stream` | 原 D HTTP 流调用及消费，包含等待、网络和消费者背压      |

首个 HTTP body chunk 可能是控制内容，不作为首 token。客户端 TTFT/E2E 来自已有发送工具真实发送、首 token 和完成时间，使用独立客户端时间域。
客户端记录的精确关联见第 4.1 节；无客户端证据时 E2E/TTFT 保持未知。

### 7.7 样本归集、分位数与详细级别

- 请求×层：按请求、generation、层及分段关联；并行贡献者按该段整体起止跨度合并，再累计各段，形成一个请求层样本。
- 请求累计：累加该请求各层有效传输耗时，形成请求样本；层间可能重叠，不等于 E2E 墙钟耗时。
- 普通阶段：使用对应有效 span 的实际持续时间。共享 batch 计算跨度只保存一次，不按成员复制或除以 batch；显示实际 batch。
- mean 为样本算术平均；P90/P99 对排序样本在 `(N-1)×分位数` 位置做线性插值，见 [benchmark_metrics.py](../../scripts/benchmark_metrics.py) 的 `linear_quantile`。
- 有效 N 是满足该指标完整性要求的实际样本数；默认仅统计显式 `measure` 正式请求。失败、取消、未完成及丢样另行标记。

`detail_level=layer` 适合 t1/t2 与主要请求阶段；锁等待、SDK 调用、Commit/Publish 等细分使用 `detail` 短时采集。
`stage` 缺少逐层传输证据时，对应指标显示不可用；不以外层跨度替代缺失指标。

## PD 双路径并行传输

当前显式启用 `PDKVoffloadConnector` 的 P/D 使用双路径联合调度，无需新增配置开关。保留 Chunked Prefill 和逐层传输，不等待整个请求计算结束。

- 同一请求、代次、层、描述符批次有两路数据时，P 先取得两路独立 Ready，再发一次联合 Pull 控制 RPC。
- D 先 Prepare/Submit CPU Pull，使 K 服务后台执行 P→K DDR READ；随后执行独立 HBM reader 的 P→D raw READ；最后等待原 CPU Pull、Commit 并发布目录。两路数据面可重叠，不依赖两个 Python 线程并发调用 SDK。
- D Runtime 锁继续保护不同任务和 Decode Get，遵守一个未决 Put 的 SDK 约束；锁不会暂停已提交的 K 后台 READ。两路不是严格同时启动，较短传输可能在另一条启动前结束，真实性能收益需实测。
- 每路分别记录原 Ready sequence 和批次完成。两路闭合后才回报联合 RPC；P 释放对应 Ready 后才进行原完成握手，源 storage 仍受逐层 future 和原生物理复用门控保护。
- 某一路失败仍处理另一条已提交路径；不能逆转既有 Commit，也不重发原 READ。DMA/Commit 状态不确定时保留源、目的、Put/Ready 和错误状态，不放行 Decode。丢失 ACK 只查询原任务。
- 无完整块、无 HBM 接收段或批次数不同的情况，不创建空传输；剩余批次沿用单路径调用。注册前握手检查 D 的 `parallel_pull_v1` 能力，双路 plan 再核对一次，旧 D 不静默回退，必须先更新并重启 P/D。

P/D 和 K 的依赖版本及切换顺序见 [2A+2K 安装部署说明](../kvaf_pd_2Anodes_2Knodes_configuration.md)。

采集开启时，D 的 `D.control.pull.cpu` 包含 Prepare/Submit 到 Wait/Commit/发布的 Host 区间，`D.control.pull.npu` 记录独立 raw READ 控制区间；两者可以重叠。P 的 `connector.pull_pair.npu/cpu` 共用一次 RPC 包络，明确标记 `paired_rpc`，不能当成两个独立传输耗时，也不能据此推导设备 DMA 掩盖率。请求/层的允许传输到完成确认口径保留；旧 Pull RPC 兼容统计在联合调用上表示共同 RPC 包络，报告会提示此边界。原采集关闭路径不创建新观察资源。

验证：复用 CPU 字节级 TCP、分段、TP/MTP、取消与完成恢复用例；使用独立后台 CPU 传输替身验证其在 raw READ 期间推进，并验证原 Runtime 锁仍被持有。此验证证明调度与生命周期，不替代真实 Ascend/K 设备的精度、重叠和性能 A/B 测试。

## 概览负载、请求 Rank 和计时说明

- 负载卡片前两项依次为 D 单卡目标 `Batch Size=4`、请求负载 `Target Concurrency = 32`（数值来自本轮配置，不固定为示例值）。目标不等于实测调度 batch；TP>1 时每 DP 目标不能解释为单卡 batch。
- 请求明细新增 D DP Rank 列。新版分析从 D 来源的显式 DP Rank 与同请求/代次事件成员关系建立映射，保留在整组摘要内，轻量及定向 full 导出均可显示。多个来源保留并在提示中列出主机/引擎；缺失显示未知，不由 P TP、请求顺序或并发推算。旧 full Trace 可尝试按来源及原始事件关联，旧轻量文件需重新导出才能补齐。
- “指标口径与测试轮次”中每项可展开查看起止边界、公式、样本单位及限制：TTFT/E2E/请求 TPOT 按请求；公共窗口 TPS/TPOT 按有效整组轮次；阶段按同请求同域主区间并集；传输区分请求×层和请求累计。首页指标卡可直接跳到对应公式。新版联合 Pull 的 P 侧包络纳入传输阶段并集，两路重叠不重复计数，不解释为纯 DMA。
- 请求时间轴刻度改为相对 `HH:MM:SS.mmm`。零点固定为所选请求/代次、时间域、Rank 的首个计算或通信观察事件；分段/层筛选、缩放、平移保持该零点，切换请求或来源重新确定。耗时数值仍以 ms 展示，SVG/PNG 沿用相同刻度，SVG 元数据保留原始窗口及相对零点。该格式不是系统墙钟，也不建立跨主机时钟映射。

展示改动无需重启推理服务。Rank 摘要和联合 Pull 阶段识别需要用新版脚本从已有 P/D 采集重新导出，无需重新发送请求；缺失的采集证据不会被补造。

指标范围与样本粒度分开标注：TTFT/E2E/请求 TPOT 是系统入口的单请求样本及跨请求分布，不能解释为单卡均值；TPS 是本轮完整请求集合的系统总吞吐（实际参与 D Rank 以采集为准），不除以 DP/TP，公共窗口 TPOT 是系统吞吐折算的每请求等效值；Batch Size 是每 D DP 目标，仅 TP=1 时为单卡。阶段指标来自关联进程/Rank 的 Host 区间，跨请求汇总，不冒充完整系统时延或单卡算子时长；传输包含实际 TP 贡献汇总，不按卡统计独立带宽。
