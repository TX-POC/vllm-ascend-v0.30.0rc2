# KVAF 1P1D 双机部署配置说明（P 八卡 / D 八卡）

本文的 P/D 原生参数对应 [P 启动脚本](../scripts/p_start.sh) 和 [D 启动脚本](../scripts/d_start.sh)。
安装、SDK 路径和当前 K 路由见 [2A+2K 安装部署说明](kvaf_pd_2Anodes_2Knodes_configuration.md)。
第 8 节保留历史单 K 配置。

## 1. P/D 配置总览

| 项目 | P 节点 | D 节点 |
| --- | --- | --- |
| 业务 IP | `141.62.38.12` | `141.62.38.24` |
| 物理 NPU | `0,1,2,3,4,5,6,7` | `0,1,2,3,4,5,6,7` |
| TP / DP / 本地 DP / PP | `1 / 8 / 8 / 1` | `1 / 8 / 8 / 1` |
| EP | 开启，本机 EP8 | 开启，本机 EP8 |
| HTTP / DP RPC 基础端口 | `8100 / 13389` | `8200 / 13489` |
| PD 角色 | `kv_producer`，产生并提供 Prefill KV | `kv_consumer`，接收 KV 并执行 Decode |
| Target 主模型 | `FULL_DECODE_ONLY` | `FULL_DECODE_ONLY` |
| MTP Draft | `deepseek_mtp`，默认 1 个推测 token，eager | `deepseek_mtp`，默认 3 个推测 token，eager |
| KVAF Runtime 开关 | `enabled=false` | `enabled=true` |
| 传输协议 | `request_level_transfer=true`，`source_tp0_only=false` | 请求级传输，使用相同的源模式 |
| 字节诊断 | `diagnostics_requests=0`、`verify_kv=false` | 同 P |
| 原生 prefix caching | 开启 | 关闭 |
| LMCache 本地 DDR 前缀缓存 | 可选，默认关闭，依赖原生 prefix caching | 不启用 |

Proxy 在 12 号容器监听 `8000`。P/D 的 EP 各在本机。两台 K 的地址和端口见安装部署说明。

## 2. 原生模型、并行和资源参数

以下字段直接跟在 `serve` 后，不放进 `--additional-config` 或 `--kv-transfer-config`。

| 参数 | 本次取值（P / D） | 作用与单位 | 修改要点 |
| --- | --- | --- | --- |
| 模型位置参数 | 两端 `/home/models/GLM-5.3-w4a4c8-mxfp4` | 本地权重、模型和 tokenizer 配置来源 | 两端使用相同权重、tokenizer 和量化配置 |
| `--served-model-name` | `glm / glm` | HTTP API 使用的模型名 | 请求 JSON 中的 `model` 与之匹配；不负责选择磁盘模型 |
| `--host` | `0.0.0.0 / 0.0.0.0` | HTTP 绑定地址 | `0.0.0.0` 是监听地址；Proxy 和其他节点使用实际业务 IP |
| `--port` | `8100 / 8200` | HTTP TCP 端口 | 与 Proxy 的 prefiller/decoder 端口同步修改 |
| `--tensor-parallel-size` | `1 / 1` | 主模型张量并行度 TP | D 的 LMHead 独立分组 |
| `--data-parallel-size` | `8 / 8` | 全局数据并行引擎数 DP | 两端各有 8 个 DP 引擎 |
| `--data-parallel-size-local` | `8 / 8` | 本机 DP 引擎数 | 两侧均使用单机内部 DP 和单个 API 进程 |
| `--data-parallel-address` | P `.12`，D `.24` | 各自 DP 组的协调地址 | 不是 K 地址，也不是 P/D KV 传输目标 |
| `--data-parallel-rpc-port` | `13389 / 13489` | 原生 DP RPC 基础端口 | 不替代 HTTP、PD 控制或 HCCL 的其他端口 |
| `--pipeline-parallel-size` | `1 / 1` | 流水线并行度 PP | 当前 PD 实现校验 PP=PCP=DCP=1；不要仅改 PP 来扩展部署 |
| `--distributed-executor-backend` | `mp / mp` | 原生多进程执行后端 | 沿用当前本机八卡进程组织 |
| `--enable-expert-parallel` | 两端开启 | 在各自并行组内分配 MoE 专家计算 | 改为关闭涉及专家布局与通信变化，需要重新验证 |
| `--seed` | `1024 / 1024` | 随机种子 | 有助复现；不能保证不同并行拓扑输出逐 token 相同 |
| `--max-model-len` | `133120 / 133120` | 单序列输入与输出合计的 token 上限 | 128K 输入加 1K 输出共 132096 token；P/D 有效 drafter 长度须匹配 |
| `--max-num-batched-tokens` | `4096 / 384` | 每个引擎单次调度的 token 预算 | P 可分块执行长 Prefill |
| `--max-num-seqs` | `16 / 12` | 每个引擎的并发序列上限 | D 有 8 个引擎，实际请求分布由路由和调度决定 |
| `--gpu-memory-utilization` | `0.95 / 0.95` | 每实例设备内存预算比例，范围按 vLLM 校验 | 作用于 NPU HBM 预算，不是 K DDR 比例，也不是只给 KV 的固定比例 |
| `--trust-remote-code` | 两端开启 | 允许加载模型目录中的自定义代码 | 保留已验证模型的加载方式 |
| `--quantization` | `ascend / ascend` | 选择 Ascend 量化实现 | 权重实际位宽由模型量化配置决定；不等价于将全部权重设为 fp8 |
| `--no-enable-prefix-caching` | P 使用 `--enable-prefix-caching`，D 关闭 | 控制原生前缀复用 | P 侧使用 GLM DSA 和 eager MTP1 |
| `--block-size` | `128 / 128` | 每个 KV block 的 token 数 | 当前 PD Target DDR 路径使用 block-128、656 bytes/token 的 C8 布局 |
| `--kv-cache-dtype` | `fp8 / fp8` | 主 KV cache 数据类型 | 与 indexer dtype、模型布局及 TP0-only 约束一起核对 |
| `--attention_config.indexer_kv_dtype` | `fp8 / fp8` | Indexer KV cache 数据类型 | 与主 KV dtype 是两个字段；本次两端均为 fp8 |
| `--worker-cls` | 两端 `vllm_ascend.distributed.kv_transfer.kvaf.pd.worker.PDKVWorker` | 显式选择 PD Worker / Runner 接入 | 必须与 `PDKVoffloadConnector` 配套，不能只填 Connector 而使用普通 Worker |

`gpu-memory-utilization`、`max-model-len`、`max-num-seqs`、`max-num-batched-tokens` 和图 workspace 共同影响 HBM 使用。
单独提高其中某个值不代表当前硬件能承载对应负载；扩大并发后同时核算 HBM 热区、staging、图捕获和 K DDR。

## 3. 图模式、异步调度与 MTP

| 位置 / 参数 | P 值 | D 值 | 作用 |
| --- | --- | --- | --- |
| `--compilation-config.cudagraph_mode` | `FULL_DECODE_ONLY` | `FULL_DECODE_ONLY` | 两侧 Target 的 Decode 可使用整图，普通 Prefill 走 eager |
| `--async-scheduling` | 显式传入 | 显式传入 | 使用原生异步调度，KV 传输仍按完成确认推进 |
| `--speculative-config.method` | `deepseek_mtp` | `deepseek_mtp` | 选择原生 MTP；当前 PD 也接受方法名 `mtp` |
| `--speculative-config.num_speculative_tokens` | `1` | `3`，LIFetchV2 支持 `2`、`3` | 两侧分别设置每轮候选数 |
| `--speculative-config.enforce_eager` | `true` | `true` | 仅控制 Draft 执行模式；不会关闭 D Target 的 Decode 图模式 |

P=1 适用于只有一个 packed C8 MTP KV 层的模型，例如本指南的 GLM。两侧有效 drafter 长度上限须一致。如需将 P 改为 MTP3，需同时关闭 P 前缀复用和依赖 MTP1 的源复用优化。
D=4、5 需切换到 BatchGet，分别需要支持至少 5、6 query 的 KVIP LIDU。旧算子只支持 4 query，D Worker 在分配缓存前会报告能力错误。
新算子的 KVIP Python 入口须匹配现有 out-parameter 接口和 profiling 张量布局，并通过 `kvip.lidu.pd_query_layout` 提供二元组
`(最大 query 数, 每请求描述符槽数)`。例如固定 6-query、TopK=2048 的布局可提供 `(6, 12288)`。
D 的 `hot_tokens` 至少覆盖 `max(8192, (1 + num_speculative_tokens) × 2048)`，并按 128 对齐。

两侧的 `--compilation-config` 使用以下取值。

```json
{
  "cudagraph_mode": "FULL_DECODE_ONLY"
}
```

D 另在 `--additional-config` 中配置以下子对象。

```json
{
  "ascend_compilation_config": {
    "enable_npugraph_ex": true,
    "enable_static_kernel": false,
    "enable_super_kernel": false
  }
}
```

| `ascend_compilation_config` 字段 | 本次 D 值 | 当前字段默认值 | 作用与依赖 |
| --- | --- | --- | --- |
| `enable_npugraph_ex` | `true` | `true` | 选择 Ascend npugraph_ex 图优化路径；不支持该能力的硬件 profile 会将其关闭 |
| `enable_static_kernel` | `false` | `false` | 是否生成用于图执行的静态 shape kernel；开启时要求 npugraph_ex 开启 |
| `enable_super_kernel` | `false` | `false` | super kernel 图优化配置；开启时要求 static kernel 开启 |

`enable_static_kernel=false` 不等于关闭图模式。本文将两个 kernel 开关都显式置为 false，保持实测组合。
源码在只传 static kernel 开关且省略 super kernel 时有默认联动，不应将两者视为始终互不相关。
图回放要求相关 buffer 地址和容量稳定；调整并发、MTP、热区或布局后重启并重新捕获，不能在线修改后继续复用旧图。
配置启用不等于证明每个 batch 都实际命中图回放，需结合启动捕获和运行日志判断。

## 4. PD Connector：角色、地址与传输控制

本节所有字段放在 `--kv-transfer-config` 内，KVAF Runtime 字段另见第 6 节。

| 字段 | P / D 基线 | 作用与修改约束 |
| --- | --- | --- |
| `kv_connector` | 两端 `PDKVoffloadConnector` | PD 功能的显式入口 |
| `kv_connector_module_path` | 两端 `kvaf_pd_transfer_stats_connector` | 从 `scripts` 导入，采集开关位于 `kvaf_pd_performance.json` |
| `kv_role` | P `kv_producer`；D `kv_consumer` | P 产生并注册源，D 接收并消费 KV；当前实现要求独立角色 |
| `kv_port` | 两端填写 `31000` | D 控制监听基础端口；P 仍按 `decode_endpoints` 寻址，不能只改 P 的 kv_port 来改变目标 |
| `kv_connector_extra_config` | 以下扩展字段 | PD 实现拒绝未知字段，不放入 `additional-config.kvaf_config` |

### 4.1 Connector 扩展字段

| 字段 | 基线值 / 源码默认值 | 配置端 | 作用、单位与约束 |
| --- | --- | --- | --- |
| `decode_endpoints` | `.24:31000`～`.24:31007` / 空列表 | P | 所有 D worker 的控制地址，非空、无重复；不是 D HTTP 或 K endpoint |
| `enable_prefill_lmcache` | `false` / `false` | 仅 P | 原生 HBM 命中后从本机 DDR 补齐连续前缀。保留 `--enable-prefix-caching`，详见 [LMCache 安装与启用](kvaf_pd_2Anodes_2Knodes_configuration.md#lmcache-安装与启用) |
| `source_tp0_only` | `false` / `false` | P/D 一致 | 设为 true 时仅 P 逻辑 TP0 参与源注册和传输 |
| `initialization_coordinator` | 空字符串 / 空字符串 | 仅 D | 同一 K endpoint 初始化的准入门控；空字符串关闭门控，不能理解为初始化完成 |
| `timeout` | `600` / `120` | P/D | 秒，范围 1～3600，控制 PD 控制操作及初始化等待预算；不改 SDK 内部 socket 超时 |
| `diagnostics_requests` | `0` / `0` | P/D | 整数 0～16；D 每 worker 选择有限请求代数，P 配合诊断；0 关闭诊断对象 |
| `verify_kv` | `false` / `false` | P/D 一致 | 对诊断请求做有效 KV 字节校验；设 true 时要求 `diagnostics_requests>0` |
| `control_backlog` | 未显式配置 / `128` | 仅 D | 控制监听的 TCP 等待队列，整数 1～4096；不是推理并发、线程或 Jetty 数；P 显式填写会报错 |
| `final_contribution_fast_path` | `true / false` | 仅 D | 请求级配置自动启用末段贡献快速路径 |
| `cpu_eids` | 未配置 / `{}` | P/D | 可选：物理 NPU ID 字符串到本地 NPU EID 的覆盖，用于 CPU Pull 路径；不是 K CPU EID |
| `npu_eids` | 未配置 / `{}` | P/D | 可选：同类映射，用于 NPU HBM READ 路径 |

EID 映射使用规范十进制键，如 `"0"`，值为 32 位十六进制字符串。缺省由 SDK 发现，不把旧设备 EID 当作通用常量。

对现有部署，升级时从 P 的 `kv_connector_extra_config` 删除
`prefill_kv_overlap`、`mtp_source_overlap`、`mtp_dedicated_d2d`、`mtp_async_ack_complete`、
`mtp_early_production_event` 和 `mtp_wait_profile`。P/D 都删除 `control_connection_reuse`，
D 同时删除 `nonfinal_completion_fast_path`。旧字段会触发 Connector 的未知字段校验。

在支持的 GLM DSA eager Prefill 中，P 从原生物理 block table 核对读写冲突。Target 每层最多保留三笔在途发送，
MTP 每层两笔。同层 chunk 按序发送。图回放、清零、块复制、恢复和写入范围未知的路径保留必要的等待。

满足原生 SFA 和 slot mapping 约束的单层 packed C8 MTP1 eager 路径，按实际 draft 写入范围检查冲突。
早生产事件记录于 draft forward 返回后。写入通知或 stream 校验失败时使用收尾事件，发送仍等待 proposal 成功。
MTP 使用独立的 NPU 源组和发送线程。业务完成确认后，清理 ACK 进入有界后台队列，队列满时同步清理。

### 4.2 D 控制端口计算

当前代码按以下公式建立 D listener：

```text
D 控制端口 = kv_port + 全局 DP rank × TP size + TP rank
```

本次 D TP=1、DP rank=0～7，所以端口为 `31000`～`31007`，P 必须完整列出这八个地址。
控制连接用于注册和协调；实际 HBM Pull 还使用 SDK ticket 返回的动态监听端口。
`control_backlog` 的实际效果受 D 网络命名空间中的 `net.core.somaxconn` 限制；增加它不能修复 UB 数据面或 MR 探测错误。

P 通过 `hello` 自动协商控制协议。每个 P Worker 对每个支持 V2 或 V3 的 D peer 最多复用四条业务连接。
普通操作最多同时占用三条，给完成确认、状态查询等操作留出一条。池满时按超时预算等待，避免突发建连。
注册等初始化操作仍用短连接。旧 D 只支持 V2 时沿用 V2，未声明 V2 能力时使用短连接。

先启动更新后的 D，再启动更新后的 P。本例中，每个参与传输的 P Worker 启动日志应有
`reused_peers=8 control_v3_peers=8`。V3 对双向控制消息载荷校验 CRC32，`complete` 和
`ack_complete` 成功应答的载荷为 1 字节。校验不覆盖经 SDK 传输的 KV 数据。

断连或帧校验失败会淘汰该连接。P 按原任务的 `status` 核对 Pull 序号或完成状态，避免重复发起 DMA。
`status` 和 `ack_complete` 在各自剩余时间内最多重试一次。P 的 `KVAF PD control recovered`
记录恢复方式，`cleanup unconfirmed` 表示业务已完成但清理未确认。排障时用 P 的本地地址、D 的控制端口和
`rpc_id` 对照 D 的 `KVAF PD control session closed` 日志。不同连接池的编号可能重复。

D 的异步 `KVAF decode Put` 统计中，`peak_background_ms` 为窗口内最长后台执行时间，
`peak_wait_ms` 为最长前台等待时间。单次前台等待达到 50 ms 时，该窗口汇总以 WARNING 输出。

D 对已确认 Pull 和 DDR 提交的中间段走完成快路径。末段是否提前确认由 D 的
`final_contribution_fast_path` 控制，默认 `false`。所有必要贡献收齐后，最后一次发布在 Runtime 锁内完成。
按需采集时可用 `D_NONFINAL_COMPLETE_FAST`、`D_FINAL_CONTRIBUTION_COMPLETE_FAST` 和 `RECEIVE_GATE_READY` 确认行为。

### 4.3 TP0-only 的适用范围

如改用 `source_tp0_only=true`，要求模型类型 `glm_moe_dsa`、D TP=1、主 KV 与 Indexer KV 均 fp8，
并显式设置 `enable_dsa_cp=false`、`c8_enable_reshape_optim=false`。
逻辑 TP0 不一定是物理 NPU 0；`ASCEND_RT_VISIBLE_DEVICES` 重排后仍按逻辑 rank 判断。

改为原始全建链时，P/D 同时设为 false 或同时删除该字段，停止并排空旧 P/D 后重启。
全建链增加参与注册的 P rank；MR 数、源组数不等于实测 Jetty 数，必须重新验证初始化、资源占用和精度。
P 预注册所有 D，不表示一个推理请求会被广播给全部 D；单请求使用实际路由到的 D。

短请求的主 KV 直推 D HBM。长请求的完整主 KV 页从 P HBM 进入 K DDR，Indexer、scale、tail 等按实现进入 D HBM，
D Decode 再按 Hot/Get 和 ABC/tail 规则消费。不能将所有 PD 流量都归为 K DDR 或将它们都视为图内算子。

## 5. Ascend `additional-config` 参数

| 字段路径（相对 `additional-config`） | P / D 基线 | 源码默认值 | 作用及注意点 |
| --- | --- | --- | --- |
| `enable_cpu_binding` | `true / true` | `true` | 启用框架 CPU 绑核能力；不等价于 K 内存 NUMA 绑定 |
| `enable_dsa_cp` | `false / false` | `false` | DSA 上下文并行计算开关；false 不关闭 Indexer 或稀疏注意力；TP0-only 要求关闭 |
| `multistream_overlap_shared_expert` | `true / true` | `false` | 共享专家计算与路由专家等工作的多流重叠；不控制 PD 或图模式；基线显式开启，删除后默认关闭 |
| `c8_enable_reshape_optim` | `false / false` | `true` | C8 缓存 reshape 优化路径；TP0-only 要求显式 false，不能随意删除此项 |
| `recompute_scheduler_enable` | P 未配置，D `true` | `false` | D 使用 `scheduler_config` 下的重计算调度配置 |
| `finegrained_tp_config.lmhead_tensor_parallel_size` | P 未配置；D `8` | `0` | 为输出 logits 的 LMHead 建立独立并行组，不把整个 D 主模型改为 TP8 |
| `enable_mlapo` | P 未显式配置；D `true` | `true` | 允许受支持的融合注意力预处理路径；实际选择仍检查量化类型、模型层与硬件，true 不保证每层都走 MLAPO |

共享专家重叠在某些其他配置下会被框架关闭，例如 `enable_fused_mc2=1`；本基线不据此新增其他开关。
遇到共享专家函数栈仍需查看最终异常，不能仅按开关取值认定故障原因。

### 5.1 D 的 LMHead TP8 为什么可与主 TP1 共存

`--tensor-parallel-size=1` 定义主模型 TP；`lmhead_tensor_parallel_size=8` 选择细粒度 LMHead 分组。
当前实现沿 DP rank 维度为相同 TP rank 组建该分组，因此本次 D 的 8 个 DP rank 可以组成 LMHead TP8。
配置要求细粒度分组大小能整除 DP 大小，改变 D DP 时须一起核对；不能因主 TP1 就将 LMHead TP8 判为无效。

### 5.2 D 端重计算调度

D 在 `--additional-config` 中使用嵌套配置和 JSON 布尔值。迁移时删除旧的顶层同名字段。

```json
{
  "scheduler_config": {
    "recompute_scheduler_enable": true
  }
}
```

## 6. `additional-config.kvaf_config`：SDK、DDR 和执行资源

| 字段 | P / D 基线 | 源码默认值 | 作用、单位与限制 |
| --- | --- | --- | --- |
| `enabled` | `false / true` | `false` | D 启用 KVAF Runtime；P 必须为 false，但其 PD producer 仍由 Connector 启用 |
| `build_dir` | 两端 `$kvaf_build` | 空字符串 | SDK 编译产物根目录，由各自的环境文件或构建路径指定 |
| `cpu_address` | 两端未配置 | `127.0.0.1:28999` | 未命中物理卡路由时的回退地址 |
| `cpu_addresses` | D 使用八个独立端点 | `{}` | 物理 NPU 0～3 对应 .73，4～7 对应 .71 |
| `ddr_size_gb` | P 未配置；D `256` | `1.0` | 每个 D worker 的 DDR 预算；代码按 GiB，即 `2^30` bytes 换算；须为正有限数 |
| `npu_core_count` | 两端未显式配置 | `2` | 传给 SDK 的 AIV 执行核数；框架允许整数 1～48，不是 TP、DP 或 CPU 核数 |
| `jettys_per_core` | 两端未显式配置 | `2` | 每核 Jetty 配置；框架允许整数 1～64，不代表整机队列总数 |
| `hot_tokens` | D `16384` | `8192` | 每请求每层的历史热区容量。至少 8192 token，按 128 对齐 |
| `put_interval_steps` | D `32` | `32` | D 上所有请求共用的 Decode Put 提交窗口，单位为调度轮 |
| `put_overlap_steps` | D `8` | `8` | 为后台 Put 和后续 forward 重叠预留的 ABC 空间，单位为调度轮 |
| `hbm_group_size` | D `4` | PD `1` | `1` 逐层存放，`4` 对 D 侧完整的四层 Target 组启用计算 HBM 交错布局 |
| `decode_backend` | D `li_fetch` | `batch_get` | `li_fetch` 使用 KVIP LIFetchV2 执行 D 端 Decode 的索引和取数 |
| `enable_miss_stats` | D `true` | `false` | 开启 LIFetchV2 的历史 KV Miss 率日志，BatchGet 沿用原有统计 |
| `batch_get_backend` | 两端未配置 | `null` | 旧版 BatchGet 专用参数，与 `transport_backend` 互斥 |
| `autotune_backends` | 两端未配置 | `null` | D 使用固定的 `transport_backend="aiv_direct"` |
| `verify_put` | 未显式配置 | `false` | Put 抽样回读校验入口；与 Connector 的 verify_kv 不同，本次不新增开启 |

表中未配置的 P 侧默认值不表示 P 自动建立对应 DDR Runtime；PD 校验要求 P enabled=false。
`build_dir/python` 被加入 PYTHONPATH，实际 `kvaf` import 还会校验位于该目录下，防止导入旧 binding。
PD loader 检查多 MR Pull API、`ReadyToken.mr_id` 等接口；P/D binding 与 K 服务必须来自同一 SDK 提交。

`scripts/d_start.sh` 将以下参数写入 D 的 `additional_config.kvaf_config`。自定义 D 启动脚本可在现有配置中按需加入这些字段。

```json
{
  "put_interval_steps": 32,
  "put_overlap_steps": 8,
  "hbm_group_size": 4,
  "decode_backend": "li_fetch",
  "transport_backend": "aiv_direct",
  "resident_threshold": 32768,
  "logical_history_to_target_ratio": 5,
  "hot_tokens": 16384,
  "decode_prefetch_next_layer": true
}
```

`hbm_group_size=4` 启用四层交错布局。
该开关只改变 Target 的 Hot、ABC 和回放暂存区。P→D 的接收区、Block 地址偏移、Indexer、MTP 和 K 端 DDR 仍按层独立。
保持 `physical_group_size=1`，不启用 Packed Put。恢复逐层布局时将 `hbm_group_size` 改回 `1` 或删除该字段。

D 每请求每层的 ABC 容量为 `align128(384 + (1 + num_speculative_tokens) × (put_interval_steps + put_overlap_steps))`。
MTP3 使用默认配置时为 640 token。后台 Put 按共享窗口收集各请求已确认的完整页，完成后发布 DDR 地址。
ABC 复用、请求释放和同步 Prefill Put 沿用 v0.30.0rc2 的等待条件。`verify_put=true` 时同步回读校验。
D 主层使用 LIFetchV2，逐层预取和恢复读取使用 AICPU GatherRead。
依赖检查和验证方法见 [D 端 LIFetchV2](kvaf_pd_2Anodes_2Knodes_configuration.md#d-端-lifetchv2)。

### 6.1 DDR 容量计算

```text
每 worker 预算 = 256 × 2^30 bytes
8 个 D worker 的合计预算 = 2 TiB
实际 slot 容量 = floor(预算 / 对齐后的 slot_size)
```

当前 PD 用 128-token × 656-byte payload，并按 slot 对齐向下取整；初始化的实际字节数可略低于配置预算。
同一 worker 的预算覆盖该 Runtime 的 Target DDR 层存储，各层共用 256 GiB。
宿主机还要预留 SDK、系统和其他进程内存；增大 DDR 不会自动扩大 NPU hot cache。

### 6.2 地址优先级与初始化门控

`cpu_addresses` 按实际物理设备 ID 查找，未命中回退到 `cpu_address`。
同一 K endpoint 的 D 应使用同一个协调器及同一种 endpoint 字符串；不同 IP/主机名别名不会自动归为同一门控键。
协调器只控制初始化准入，不承载 KV 数据，不是用于修复 MR READ 失败的重试服务。
初始化失败可封锁对应 endpoint；不能在旧初始化仍执行时重启协调器放行新一轮。

## 7. 启动环境变量和日志

以下是实测脚本中的设置值，不作为其他硬件/软件版本的默认值声明。
HCCL、torch_npu 和驱动相关变量的具体实现以部署的配套版本为准。

| 参数 / 变量 | 本次值 | 作用与范围 |
| --- | --- | --- |
| `local_ip` | P `.12`，D `.24` | shell 变量，供本机业务 IP、DP 地址及通信变量使用；不是自动修改 JSON 地址的模板 |
| `nic_name` | `enp34s0f1` | shell 网卡变量，须与当前网络命名空间一致 |
| `LMCACHE_CONFIG_FILE` | P 启用时按拓扑选择 | TP1 / DP8 使用 [独立缓存](../scripts/lmcache_p.yaml)，TP8 / DP1 使用 [TP0 单副本](../scripts/lmcache_p_tp.yaml)。自定义绝对路径会覆盖自动选择，详见 [LMCache 安装与启用](kvaf_pd_2Anodes_2Knodes_configuration.md#lmcache-安装与启用) |
| `VLLM_HOST_IP` | 本机业务 IP | 框架使用的本机地址；不等价于 HTTP 的 `--host 0.0.0.0` |
| `HCCL_IF_IP` | 本机业务 IP | HCCL 网络地址选择 |
| `GLOO_SOCKET_IFNAME` | `enp34s0f1` | Gloo socket 网卡选择 |
| `TP_SOCKET_IFNAME` | `enp34s0f1` | TP socket 通信网卡选择 |
| `HCCL_SOCKET_IFNAME` | `enp34s0f1` | HCCL socket 网卡选择，不是 KVAF UB EID 覆盖 |
| `ASCEND_RT_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` | 限定可见物理 NPU 及逻辑顺序；调整后核对物理 ID 路由 |
| `PYTHONPATH` | DeepGEMM、框架 `scripts` 和 SDK `build-npu/python` | 保留 KVIP 环境和已有路径 |
| `source "$kvip_root/scripts/env.sh"` | P/D 均执行 | 加载已构建 KVIP 的运行环境；不能替代编译 |
| `HCCL_DFS_CONFIG` | `task_exception:off,inconsistent_check:off` | 当前 HCCL 任务异常与一致性检查策略配置 |
| `HCCL_CONNECT_TIMEOUT` / `HCCL_EXEC_TIMEOUT` | `1800 / 1800` | HCCL 建链/执行超时，单位秒；不同于 PD timeout=600 |
| `HCCL_BUFFSIZE` | P `1024`，D `400` | HCCL 通信缓冲区配置，文档单位 MB；实际内存开销由配套库决定，不是 DDR region 大小 |
| `HCCL_OP_EXPANSION_MODE` | `AIV` | HCCL 算子展开方式；不表示所有 KVAF PD 搬运都使用同一 AIV 路径 |
| `HCCL_INTRA_PCIE_ENABLE` / `HCCL_INTRA_ROCE_ENABLE` | `1 / 0` | HCCL 机内通信路径设置，不等同于关闭全部跨机 RDMA |
| `TORCH_HCCL_ASYNC_ERROR_HANDLING` | `0` | torch_npu/HCCL 异步错误处理设置；不关闭 D 的异步调度或 MTP |
| `VLLM_ASCEND_ENABLE_FLASHCOMM1` | `0` | 保留当前 FlashComm1 环境设置；配置解析还受其他通信条件影响，不能理解为关闭全部通信 |
| `VLLM_ASCEND_ENABLE_PREFETCH_MLP` | `1` | 保留用户实测环境变量；当前仓库未定位到该变量读取点，是否生效需核对配套上游，不能据设置值宣称已执行预取 |
| `OMP_PROC_BIND` / `OMP_NUM_THREADS` | `false / 10` | OpenMP 绑核及线程数设置；线程数不是整机 CPU 核预算，与 enable_cpu_binding 是不同入口 |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True` | torch_npu 内存分配器配置；不是模型图开关 |
| `TASK_QUEUE_ENABLE` | `1` | torch_npu 任务队列配置；不替代 stream/event 依赖 |
| `ASCEND_GLOBAL_LOG_LEVEL` | `3` | Ascend 运行日志级别，不控制 vLLM Python logger 的全部输出 |
| `ASCEND_PROCESS_LOG_PATH` | `pd-logs/p或d/时间_PID/plog` | Ascend 进程日志目录 |
| `PROMETHEUS_MULTIPROC_DIR` | `/dev/shm/vllm_metrics_p或d_PID` | 每轮独立的多进程指标目录，不复用旧服务目录 |
| `unset ...proxy` | 清除当前服务 shell 的代理变量 | P/D 服务连接不走这些代理；不会修改其他终端的安装代理 |

`exec > >(tee "$dir/server.log") 2>&1` 同时输出终端和日志，后续 `exec python3 ...` 保持前台运行。
不要用 `Ctrl+Z` 暂停服务或 tee；独立 metrics/log 目录也不表示旧模型进程和 HBM 已自动释放。
若要定位 SDK 原生错误，除 P/D server.log 外，也检查本轮打印的 KVAF 原生日志和 K 服务日志。

D 侧完成 KV 缓存初始化后，每个 Worker 按混部格式打印一次 `KVAF cache layout`。
表中的 GiB 统计各缓存的有效载荷。D 侧按视图分别统计主 KV、Indexer 和 Scale，排除接收暂存区及对齐填充。
`Decode admission` 给出可用于准入的 Target HBM 槽位，`Full-length decode` 按满长请求估算单卡并发上限和限制资源。
D 侧关闭前缀缓存时，APC 行仅用于对照容量。查看初始化后的设备空闲显存请看 `KVAF HBM actual | phase=ready` 的 `free` 字段。

## 8. 历史基线的 K、协调器与 Proxy 端口

| 组件 / 参数 | 本次值 | 必须对应的位置 |
| --- | --- | --- |
| K `--listen / --port` | `141.62.38.24 / 28997` | D `kvaf_config.cpu_address` |
| K `--memory-page-mode` | `default` | CPU 服务内存页模式，保留实测配置，不表示已经启用大页 |
| 协调器 `--host / --port` | `141.62.38.24 / 28998` | D `initialization_coordinator` |
| 协调器 Python | `command -v python3` | 使用宿主机解释器，不使用容器 Python 的绝对路径 |
| Proxy `--host / --port` | `141.62.38.12 / 8000` | 客户端请求入口 |
| Proxy `--prefiller-hosts / --prefiller-ports` | `141.62.38.12 / 8100` | P HTTP 服务，不是 P 的 DP RPC 端口 |
| Proxy `--decoder-hosts / --decoder-ports` | `141.62.38.24 / 8200` | D HTTP 服务，不是 D 控制端口列表 |

改变 shell 的 local_ip 不会替换内联 JSON 或其他机器的地址，需逐项对齐上表。
K 的 `LISTEN`、协调器的 `KVAF_INIT_COORDINATOR_LISTEN`、P/D `/health`、Proxy `/healthcheck` 分别证明不同组件状态。
后台 PID 存在或 HTTP 健康都不代替源 MR 探测、实际 KV Pull 和模型精度验收。

## 9. 常见修改及关联检查

| 修改目标 | 需要一起核对 |
| --- | --- |
| 更换 P IP 或 HTTP 端口 | P 本机环境、DP 地址、Proxy prefiller 地址和客户端 Proxy 入口 |
| 更换 D IP 或 kv_port | D 本机环境、DP 地址、P 的全部 decode_endpoints；Proxy decoder HTTP 地址单独同步 |
| 将 K/协调器迁移到其他主机 | 新主机监听 IP、D cpu_address/cpu_addresses、initialization_coordinator；两项服务可能独立迁移，不能只改一项 |
| 增大 D 并发 | max-num-seqs、HBM hot/staging、MTP query 数、图捕获容量和 DDR 总预算；不只增加 max-num-batched-tokens |
| 增大 K 远端 DDR | 按每 worker × DP 数核算 K 总内存，重建 Runtime；不自动增加 HBM 热区 |
| 调整 P 本地 DDR 前缀缓存 | 修改 YAML 中的 `max_local_cpu_size` 并重启 P。TP1 / DP8 按 8 个 worker 预算，与 D 端的 K 节点 DDR 配额分别核算 |
| 调整 D DP | 本地 DP、可见设备、控制端口清单、LMHead 分组整除条件及 K 总容量 |
| 开启字节诊断 | 先切到支持字节诊断的分层模式，关闭驻留直推和请求采集，再在 P/D 设置 diagnostics_requests>0、verify_kv=true |
| 恢复原始全建链 | P/D 同时 source_tp0_only=false，排空重启并重新验证源注册资源、MTP、长请求及精度 |
| 遇到 Probe rejected | 核对实际 K endpoint、同轮 CPU probe 日志、SDK 提交和 MR 数据面；延长 PD timeout 不会直接修复 |

上述运行配置不作为热更新接口。修改前停止新请求、排空并停止相关 P/D，按
`K → 协调器 → D → P → Proxy` 顺序恢复；健康且未更换的 K/协调器不要求机械重启。
K 一旦重启，旧 P/D ticket 失效，不能复用原客户端继续运行。

## 10. 源码依据

| 源码 | 本文对应内容 |
| --- | --- |
| [PD 配置校验](../vllm_ascend/distributed/kv_transfer/kvaf/pd/config.py) | 角色、端点、TP0-only、MTP、prefix cache、PP/PCP/DCP 和字段类型约束 |
| [KVAFConfig](../vllm_ascend/distributed/kv_transfer/kvaf/config.py) | Runtime 默认值、范围、DDR 与热区字段 |
| [PD Connector](../vllm_ascend/distributed/kv_transfer/kvaf/pd/connector.py) | 源 rank 选择、D 控制端口计算 |
| [PD Runtime](../vllm_ascend/distributed/kv_transfer/kvaf/pd/runtime.py) | SDK 导入检查、对齐分配、初始化门控与 dual Pull |
| [KVAF Adapter](../vllm_ascend/distributed/kv_transfer/kvaf/adapter.py) | 物理设备 cpu_addresses 优先级和原生日志路径 |
| [AscendConfig](../vllm_ascend/ascend_config.py) | 图扩展、共享专家、MLAPO、调度兼容字段与细粒度 TP 配置 |
| [并行组初始化](../vllm_ascend/distributed/parallel_state.py) | 沿 DP rank 维度建立 LMHead 等细粒度组 |
| [初始化协调器](../vllm_ascend/distributed/kv_transfer/kvaf/pd/initialization.py) | 初始化准入与失败封锁语义 |

部署脚本来自用户实测记录；本文对参数含义与源码的核对不代表新增组合已经完成硬件性能或精度验收。
