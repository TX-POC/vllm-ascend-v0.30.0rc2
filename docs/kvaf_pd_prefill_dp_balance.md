# KVAF 与 Mooncake 的 Prefill 侧 DP 负载不均排查

适用于 PD 分离、单 P 入口、单 API Server、vLLM 内部 DP。现场监控有四个 P 引擎。本文只分析 P 侧，D 侧仅作为 KV 传输的对端。插件代码以 [e5699cca0](https://github.com/TX-POC/vllm-ascend-v0.30.0rc2/commit/e5699cca0cd5d8293e806e6f79661153e36f495a) 为准，选路算法以 vLLM v0.30.0rc2 为准。复现时记录容器实际版本和本地补丁。

**先确认请求分给了谁，再判断谁完成得慢。** 当前快照能确认四个 rank 的运行中请求数不同。仅凭这份快照，无法判定 DP0 实际接收了 42% 的请求，也无法确定 KVAF 传输是根因。建议先对比完整压测轮次的完成数与本地计算量，再按需记录 API 选路和 P 侧发送等待。

- [诊断脚本](../scripts/p_dp_audit.py)支持离线比较指标和测试实例选路采集。
- [CPU 单元测试](../tests/ut/test_p_dp_audit.py)包含下文的 100 请求模拟用例。
- [HBM 预算与 OOM 排查](kvaf_pd_prefill_hbm/README.md)用于确认改动后的显存余量。

## 1. 如何解读现场数据

监控每 2 秒刷新。告警显示 `glm.e0` 的请求占比为 42%，持续 61 秒，中位数为 25%。截图这一帧的 QPS、输入和输出速率均为零，四行当前 `Req%` 都没有有效值。

| P 引擎 | Run | Wait | KV 使用率 | KV 命中率 | 最近的 Run 趋势 |
|---|---:|---:|---:|---:|---|
| glm.e0 | 0 | 0 | 32.2% | 91% | 由高转低 |
| glm.e1 | 0 | 0 | 32.2% | 91% | 由高转低 |
| glm.e2 | 5 | 0 | 32.4% | 92% | 由低转高 |
| glm.e3 | 6 | 0 | 32.5% | 92% | 由低转高 |

先核对监控程序计算 `STICKY` 的计数器、窗口长度、最小样本量和无新增完成时的处理。本仓库未提供这套看板的计算代码。若按 `vllm:request_success_total` 的增量计算，占比反映该窗口内各引擎结束的请求数。[vLLM 的指标实现](https://github.com/vllm-project/vllm/blob/v0.30.0rc2/vllm/v1/metrics/loggers.py#L1017-L1073)在请求结束时按结束原因累加这个计数器。瞬间的 `Run`、窗口占比和进程累计值分别描述不同时间范围。

**反例。** 假设共发出 100 个请求且无失败，四个 rank 各分到 25 个。若依次完成 25、25、20、19 个，则剩余 0、0、5、6 个，合计完成 89 个。这与截图的在途分布相容。模拟只说明分配均匀也会出现这种快照，无法还原历史 42% 告警。

截图累计输入 11.57M token、输出 89 token。[仓库代理](../examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py#L507-L547)要求 P 只生成 1 个 token。只有当累计值覆盖同一组正常完成的请求时，才可用 11.57M ÷ 89 粗估每条约 13 万 token。实际长度分布应以压测输入和本轮增量为准。

## 2. 请求选路与传输为什么会脱节

### 单 API Server 的选路依据

[示例代理](../examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py#L861-L909)选择 P 的 HTTP 地址。单一 P 地址下，具体 P rank 由 vLLM 内部分配。代理给同步 Decode 请求设置的 [DP rank 请求头](../examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py#L550-L569)只在 D 侧发送路径使用。自定义代理或显式指定 rank 的调用需要单独检查。

在普通生成请求未指定 rank、没有额外路由约束且只有一个 API 进程时，[DPLBAsyncMPClient](https://github.com/vllm-project/vllm/blob/v0.30.0rc2/vllm/v1/engine/core_client.py#L1418-L1489) 按下面的评分选择负载较小的引擎，同分时轮换扫描起点。

```text
score = max(inflight, waiting + running)
      + 6 × waiting × max(0, kv_usage - 0.5)
```

`inflight` 是 API 进程跟踪的未结束请求数。其余三项来自引擎负载快照与本地更新，`kv_usage` 使用 0 到 1 的比例。按截图这一帧，四个引擎的附加惩罚均为零。选路时的历史分数仍要读取当时的数据。评分未直接计入剩余计算 token、KV 在途字节、Source 锁等待或对端确认时长。

### KVAF 请求级传输的可选同分选路

在上述基线之后，P 新增 `optimize_prefill_transfer_balance`，默认关闭。
开启条件见[部署配置](kvaf_pd_2Anodes_2Knodes_configuration.md#p-侧独立完成与传输负载选路)。
先计算原生分数，仅对最低分并列的候选 rank 应用下列规则。

1. P 原生请求结束且仍需保留源页时，每个引擎为该请求记一次完整 prompt 的逻辑
   KV 量。收到 vLLM 汇总的 `finished_sending` 后清除。P 前缀命中不减去这部分工作量。
2. 按引擎忙碌时间和已释放的逻辑 KV 量估计排空速率。每次更新使用 75% 历史值
   和 25% 新值。首次有效观测直接采用新值。不到 1 ms 的窗口不更新速率。
3. 通过已有 SchedulerStats 通道在负载变化时发送快照。API 优先选择未释放量除以
   排空速率较小的候选。缺少速率时用并列候选中已有速率的均值，都没有时直接比较
   未释放量。仍然相等时保留原生轮转顺序。候选中有超过 30 秒的活跃快照时，
   本次选择回到原生逻辑。

这项估算反映相同模型和布局下的相对积压，包含等待 CPU Pull 和 D 确认的影响。
它不统计链路实际字节数、单层进度或仍在执行 Prefill 的请求。并发突发且所有
引擎都尚未报告积压时，选路沿用原生行为。该策略不强制每个 rank 接收相同请求数。

### KVAF 可能放大执行时间差的环节

| 环节 | 已核对的代码行为 | 如何验证影响 |
|---|---|---|
| 前缀命中与传输范围 | [ProducerScheduler](../vllm_ascend/distributed/kv_transfer/kvaf/pd/scheduler.py#L96-L135) 限制 D 原生缓存前缀为零。启用 P 前缀缓存后，新的 D generation 从第 0 块开始覆盖，后续分块按照已发送位置推进。 | 对比每 rank 的总输入、本地计算 token、传输计划范围和实际发送字节。不要把每个 chunk 都算成一次全量重发。 |
| 同层请求与共享 Source | [Sender._send_layer](../vllm_ascend/distributed/kv_transfer/kvaf/pd/sender.py#L751-L876) 在一个层任务中逐个处理请求。[PeerRegistration.operation](../vllm_ascend/distributed/kv_transfer/kvaf/pd/registration.py#L150-L165) 保护同一 Source Group 的操作。不同组可并行。 | 按 P rank 和 D 端点看排队、计划、Pull 与完成确认的耗时。确认慢端点是否影响同批后续请求。 |
| 在途分块反压 | [发送上限](../vllm_ascend/distributed/kv_transfer/kvaf/pd/sender.py#L22-L23)为主模型每层 3 个、MTP 每层 2 个。启用读跟踪的 Pull 路径达到上限时，[发送端](../vllm_ascend/distributed/kv_transfer/kvaf/pd/sender.py#L631-L679)会等待最早的读任务。 | 核对启动日志中的 `overlap`、`target_chunk_limit`、`mtp_chunk_limit` 和 `npu_hbm_push`。分别统计等待与计算时长。 |
| 完成、释放与复用 | [vLLM](https://github.com/vllm-project/vllm/blob/v0.30.0rc2/vllm/v1/core/sched/scheduler.py#L2360-L2385) 可先标记请求结束，再延迟释放块。[KVAF](../vllm_ascend/distributed/kv_transfer/kvaf/pd/sender.py#L1147-L1185) 等待读任务排空，随后[发布可复用前缀](../vllm_ascend/distributed/kv_transfer/kvaf/pd/prefix.py#L46-L58)。 | 对照原生完成与发送完成时间。即使 `Run=0`，仍应检查在途发送、[下一轮写入与空批次等待](../vllm_ascend/distributed/kv_transfer/kvaf/pd/runner.py#L447-L450)。 |

例如，输入 130,000 token、P 侧可复用 92% 时，忽略块边界和 MTP 修正后，本地约需计算 10,400 token。新的 D generation 仍可能需要覆盖全部 130,000 token 的 KV。命中率与传输字节的降幅不能直接画等号。比较 Mooncake 时应实测其远端缓存命中与传输范围，不能假定它一定省掉了该前缀。

## 3. 第一轮只读现有指标

以下命令从插件仓库根目录运行。使用具有 `prometheus_client` 的 Python 环境。确认地址指向 **P 的 vLLM API**，按现场配置替换端口。Mooncake 和 KVAF 分开采集，每组用独立目录。

```bash
P_URL=http://127.0.0.1:8100
RUN=kvaf-warm-01
mkdir -p "$RUN"
curl -fsS "$P_URL/metrics" -o "$RUN/before.prom"

# 在同一服务上回放一轮固定请求，待客户端结束、Run 和 Wait 归零且计数稳定。
curl -fsS "$P_URL/metrics" -o "$RUN/after.prom"
python3 scripts/p_dp_audit.py metrics "$RUN/before.prom" "$RUN/after.prom"
```

用同一 P 进程内的两个空闲快照做差，期间不要混入其他流量。切换实现或重启后重新采集起点。监控的 2 秒瞬时值不能代替这两个快照。需要确认传输排空时，还要结合 KVAF 日志。

| 输出字段 | 指标和读法 |
|---|---|
| `done` | 按模型、引擎合计所有结束原因的 `vllm:request_success_total` 增量。核对取消、失败、重试与批量 prompt 拆分。 |
| `prompt_tokens` | `vllm:prompt_tokens_total` 增量，包含命中的前缀。 |
| `local_compute` | `vllm:prompt_tokens_by_source_total{source="local_compute"}` 增量，表示[本地实际计算量](https://github.com/vllm-project/vllm/blob/v0.30.0rc2/vllm/v1/metrics/stats.py#L348-L386)。 |
| `run_start/end`、`wait_start/end` | 起止两个时刻的运行中、排队中请求数。缺少指标时显示 `-`，不能按零解释。 |

如果 `done` 接近但 `local_compute` 差异大，优先排查输入长度、冷热前缀和实际分块。如果完整轮次都接近但反复出现长尾，继续采集请求选路和发送等待。完整轮次平均值可能掩盖中间的短时偏斜。

脚本自身的单元测试只依赖 pytest 和 prometheus-client。缺少 PyTorch 时，可在仓库根目录单独运行以下命令，跳过依赖 PyTorch 的公共测试夹具。

```bash
python3 -m pytest --noconftest -q tests/ut/test_p_dp_audit.py
```

## 4. 第二轮记录真实选路

仅在单 API Server 的短时测试实例上使用。脚本在当前 Python 进程中临时包装 vLLM V1 内部选路与完成回调，保留原函数和返回值。探针会增加日志 I/O，适合定位问题。正式性能结果需要关闭探针后复测。

保留 P 侧的原有解释器、环境、模型、并行参数和 Connector。将原命令的 `vllm serve` 或 `python -m vllm.entrypoints.cli.main serve` 替换成 `python scripts/p_dp_audit.py serve`。对于[现有启动器](../scripts/start_vllm_pd.sh)，可在测试副本的最后一行沿用已构造好的 `python_bin`、`root` 与 `args`。

```bash
exec "$python_bin" "$root/scripts/p_dp_audit.py" serve "${args[@]}"
```

把该次启动的标准输出和标准错误保存到独立的 `p.log`。每个实现使用一份日志，每份只覆盖一个 API 进程和一轮待分析请求。预热时可在流量排空后单独截取测量阶段的日志。使用以下命令汇总本轮结果。

```bash
python3 scripts/p_dp_audit.py report p.log
```

| 输出 | 含义 |
|---|---|
| `picks`、`pick%` | API 实际选中该 rank 的次数与占比。选中后仍可能出现提交失败。 |
| `pre_first_finish` | 全局首个原生完成事件之前各 rank 的选中次数。适合比较同步突发请求，低并发时样本可能很少。 |
| `pinned` | 请求已显式指定 `data_parallel_rank` 的次数。非零时先检查强制选路来源。 |
| `native_done`、`pick-done` | 该 rank 映射到的原生结束数，以及选中数减结束数。差值还可能包含取消或日志缺失，不能等同于传输积压。 |
| `prompt_tokens` | 按选路时的输入 token ID 数量求和。任一请求长度未知时，该 rank 显示 `-`。 |

每条 `P_DP_AUDIT` 选路记录还包含当时的 `ranks`、`counts`、`inflight`、扫描起点 `start` 和进程内单调时间 `t_ns`。按 `ranks` 顺序解释数组，复核高占比窗口内每次选择前的负载。若要复现 61 秒告警，需先确认监控窗口和计数口径，再按相同区间截取日志。探针不记录请求正文、ID 或认证头，服务自身的日志仍按现场规范处理。

若没有 `pick` 记录，先检查实际 vLLM 版本、单 API 进程是否运行在包装器内以及 stderr 是否保留。若 `Unmapped finishes` 或 `probe errors` 非零，先查日志完整性和接口兼容性。恢复原启动命令并重启即可撤销探针。

## 5. 第三轮定位 KVAF 等待

复用[仓库性能采集工具](kvaf_pd_performance_tool/IMPLEMENTATION_STATUS.md)。按其接入说明选择 `kvaf_pd_transfer_stats_connector`，在独立短窗口内设置 `enabled=true`、`sample_rate=1.0`、`detail_level="layer"`，保持 `diagnostics_requests=0` 和 `verify_kv=false`。先检查丢样、采集预算和请求关联，再解读耗时。与选路探针分轮采集可以减少相互干扰。

| 观测点 | 重点比较 |
|---|---|
| `P.prefill_queue_wait` | 原生入队到首次调度。 |
| `P.first_schedule_to_final_kv_ready` | 首次调度到所有所需 TP 与层的末段 KV 就绪。它包括调度间隔和主机等待，发送确认可能更晚。 |
| `P.send_queue_wait`、`P.production_wait` | 发送任务等待线程执行、等待生产事件的时间。 |
| `P.source_reuse_wait` | 后续写入前等待在途读任务的时间。多个请求可能共享等待区间，不能简单相加。 |

在 [summary 输出](../scripts/kvaf_pd_performance_report.py#L1201-L1227)中，前两项由 `P DP rank timing` 按 rank 汇总。其余等待项需要结合原始事件的 worker、DP、TP 与时间段对照。不要把各 TP 的同一请求重复计数。同步记录 [控制通道恢复日志](../vllm_ascend/distributed/kv_transfer/kvaf/pd/sender.py#L31-L39)中的 `KVAF PD control recovered` 和 `KVAF PD cleanup unconfirmed`，按端点检查是否集中在长尾时段。恢复日志只能说明发生过重试或状态确认。

## 6. 对照实验、修复与验收

Mooncake 和 KVAF 使用同一组 P 卡、四个 DP rank、相同 TP/EP、单 API Server、同一请求顺序和到达节奏。对齐实际 KV 块数、模型与量化、单步 token 上限、并发上限、MTP、图模式、可比的 D 拓扑及预热方式。每次只改变一个因素，建议每组重复三轮。

1. 用等长、不同前缀的请求做首轮突发，观察首个完成前的分配情况。
2. 保持输入长度和并发，按相同方式预热重复前缀，比较 `local_compute`、传输量和各 rank 的尾延迟。
3. 回放原始混合流量，区分稳定吞吐阶段与停止发压后的排空阶段，分别报告请求数、计算 token、P 吞吐、端到端 P99 TTFT 及最后一个 rank 排空时间。

| 复测结果 | 优先处理 |
|---|---|
| 首批选路已明显偏斜 | 排除显式指定 rank、请求重试、样本过小和其他流量。逐条核对选路时的评分及版本差异。 |
| 初始分配接近，后续偏向先完成的 rank | 对照各 rank 的完成速度和剩余工作。若吞吐及 TTFT 达标，保留动态分配，避免为追求 25% 强制轮询。 |
| 分配接近，本地计算 token 集中 | 排查前缀命中、请求长度和分块调度。高命中率下单看请求数容易低估差异。 |
| 计算量接近，KVAF 发送等待集中 | 先定位慢端点和共享 Source 争用。验证独立端点间的并发改造，保留同一 Source 的互斥、同层分块顺序以及完成后释放的约束。 |
| 原生结束后仍长期存在发送积压 | 验证积压字节、等待时间与下一批选路的相关性。只有证据充分时，再评估将传输压力引入负载评分。 |

**验收以业务结果为准。** 相同输入下核对输出正确性、异常和重试，比较多轮吞吐、P99 TTFT 与排空时间，确认最差卡 HBM 余量。未经验证不要直接提高在途上限。若调整传输并发，额外回归慢对端、取消、断链、重连及在途块回收。出现数据不一致、超时、OOM 或性能回退时停止新流量，确认在途操作结束，再恢复上一版配置与代码。

本例的模拟数据只验证统计口径。现场的路由偏斜、发送反压及其相对 Mooncake 的影响仍需用同负载实测。
