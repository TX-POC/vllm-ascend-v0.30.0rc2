# KVAF 服务接入

当前支持单机 TP、Model Runner V1、GLM 的 block-128 packed C8 Target KV
（656 字节/token）、最多四个 decode query/request（含 MTP）。
已验证 TP8 基础路径，以及 TP1/DP8 图模式下的短、长输入。流水线并行和上下文并行未验证。

## 安装与启动

PD 分离部署请使用 [2A+2K 安装说明](../docs/kvaf_pd_2Anodes_2Knodes_configuration.md)。
需要在 P 本机 DDR 缓存前缀时，在 P 容器执行 `bash scripts/build_kvaf_pd.sh p --with-lmcache`，
再按 [LMCache 安装与启用](../docs/kvaf_pd_2Anodes_2Knodes_configuration.md#lmcache-安装与启用)
核对 [TP1 各卡独立缓存](lmcache_p.yaml) 或 [TP8 单副本缓存](lmcache_p_tp.yaml) 的容量。
下文的 `install_kvip.sh` 用于混部。

在服务容器中加载 CANN 环境，然后执行：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
bash scripts/install_kvip.sh
source third_party/KVIP/scripts/env.sh
```

安装脚本构建 KVAF、LIDU 和 URMA LIFetchV2。Put 和融合路径（`li_fetch`）固定使用 URMA。LIFetchV2 支持的 `max_model_len` 上限为 1024K（1,048,576 tokens），包含输出。两条 Decode 路径共用 `kvaf_transport_backend`。

`install_kvip.sh` 使用以下固定版本。

| 依赖 | 下载分支 | 固定提交 |
| --- | --- | --- |
| CacheOS/KVIP | `main` | `98e485a209d8329bdd626ac6b15143a782483f73` |
| CacheOS/KVAF | `main` | `ae2c773ffbcff2e98d9113a92b2696157c237286` |

PD 分离请使用 [PD 构建与配置](../docs/kvaf_pd_2Anodes_2Knodes_configuration.md) 中的构建入口。
PD 使用同一版 KVIP 和支持并行 Pull、HBM Push 的 KVAF-Develop `5d3efdf3`，P、D 和 K 应统一 SDK 版本。

脚本将依赖下载到 `third_party/KVIP` 和 `third_party/KVAF`。已有相同提交的检出会复用，切换提交时会备份原目录。
KVIP 原生支持 Fetch 采集，KVAF 提供设备侧 Get 和图资源接口。安装时不修改依赖源码。
BatchGet 和 +1 跟随层沿用 KVAF 默认资源。LIFetchV2 按 KVIP 默认配置分配 Fetch 核，Gather 使用 2 核，Direct 最多 4 核且受 KVAF 可用核数限制。Autotune 按对应路径配置原生 Get。
自定义 `kvaf_config` 如包含 `npu_core_count` 或 `jettys_per_core`，请移除这两项。
`--source-only` 下载并校验两份源码。`--skip-kvaf-build` 仅适用于已按当前版本构建的 KVAF。
`install_kvaf.sh` 转发到同一个安装流程。

升级后请重新构建并重启各节点的 KVAF CPU 服务，再启动 vLLM。首次升级请勿使用 `--skip-kvaf-build`。
已有 UMDK 环境可指定 `KVAF_UMDK_ROOT`、`KVAF_URMA_LIBRARY`。
KVAF 关闭时无需安装 KVIP，基础 vLLM 安装脚本不自动编译可选算子。

启动 CPU 服务，例如：

```bash
./third_party/KVAF/build-cpu/runtime/kvaf_cpu_service --listen 0.0.0.0 --port 28999
```

根据硬件拓扑选择 `--ub-device` 和 `--eid-index`。TCP 地址可达不代表 UB 链路可用。
然后编辑 `scripts/start_vllm_server.sh` 顶部配置：

```bash
kvaf_enabled=true
kvaf_cpu_address="127.0.0.1:28999"
kvaf_cpu_addresses='{}'
kvaf_ddr_size_gb=16
kvaf_hot_tokens=8192
kvaf_put_interval_steps=32
kvaf_put_overlap_steps=8
kvaf_verify_put=false
```

`cpu_addresses` 的键为宿主机物理 NPU ID，例如
`'{"4":"10.0.0.20:28999","5":"10.0.0.20:28999"}'`；未列出的卡使用默认地址，
多个卡可共用一个服务。`KVAF CPU route` 打印实际逻辑号、物理号和服务地址。
16 GiB 只是配置示例，是否可容纳请求取决于模型、长度、并发和辅助缓存。

运行 `bash scripts/start_vllm_server.sh`。修改容量或路由后须重启服务；
`kvaf_enabled=false` 使用原生 KV 路径，不需要 KVAF CPU 服务或 KVIP。
绑核与共享专家流水重叠在开关两种情况下均默认开启，比较性能时保持配置一致。

## Decode 路径选择

启动脚本顶部配置 `kvaf_decode_backend=batch_get`（默认）或 `li_fetch`，修改后重启服务。
`batch_get` 使用 LI → LIDU → BatchGet，`li_fetch` 使用 KVIP LIFetchV2。两条路径均由 SFA 消费结果。
开启 `kvaf_decode_prefetch_next_layer` 后，组内首层计算映射，后续层复用映射并预取各自的 KV。
满足条件的多卡融合 Decode 在 Target DP 归约期间准备本地输入，待归约完成后再选择图和处理补齐行。

每个 worker 在启动时用 C++17 编译器构建 CPU LRU。构建或加载失败时沿用 KVIP SlotLRU。
后台线程从已完成的反馈中选择最新快照。缓冲区满时可跳过本轮 LRU 更新，仍会检查设备状态。
新请求首次使用时初始化候选表，后续按请求槽复用。调整 batch 行顺序时从设备表重新取行。

切换 backend 时保持模型、容量、TP/DP 和图配置一致；重启服务后运行
`bash scripts/test_model_curl.sh` 比较短、长输出，重复运行验证 prefix-cache 命中。
`bash scripts/test_model_curl.sh long --level 4 --data-parallel-size 8 --check-code` 向每个 DP 并发发送 4 个带独立验证码的请求，逐条核对最终回答。省略 DP 参数时 level 为总并发。省略 --check-code 时保留原文，仅检查 HTTP 和生成文本。

## 数据与容量约定

- Prefill 使用分层 chunk 暂存区，稳定完整块 Put 到 DDR；历史按请求/层组/chunk
  获取一次，四层共享 LI 的组一起读取。混合 prefill/decode 批次按请求分别处理。
- Decode 新 KV 写入请求的 ABC 环。启动脚本默认 `kvaf_hot_tokens=16384`，表示每请求每层的历史热槽数。
  ABC 容量按
  `align128(384 + 最大每轮query数 × (put_interval_steps + put_overlap_steps))` 计算，
  默认周期 32 轮、重叠余量 8 轮，MTP3 时为 640 token。
  热槽数必须至少 8192 且按 128 对齐，并受 LIDU 映射容量上限约束。
- 使用共享 Target 页池（`kvaf_resident_threshold > 0`）时，`kvaf_hot_tokens` 也可填写 JSON 数组。
  按模型顺序为每个 Index 共享组指定一个容量。GLM-5.3 的 21 组示例见启动脚本。
  同宽组之间可共享页预算。调整各组容量时应同时检查启动日志中的可用并发。
- 卸载请求在 Prefill 期间用已有前缀和新计算的完整页填充末尾热窗口，未满页保留在 ABC。
  短于 2048 token 的上下文走专用密集映射路径。
- 单层 Runtime 使用 656 字节/token，四层组使用 2624 字节/token，布局为
  `[token, local_layer, 656]`；组内共享 LIDU、双表、LRU 和 Get，SFA 使用各层索引。
- `kvaf_ddr_size_gb` 是每 worker 全部层的总预算，不是每层或每 Runtime 的预算。
  各 Runtime 按 Target KV 的页大小、层组数及槽位对齐分配 DDR 预算。
- Target 原始全长 HBM 页已移除；Indexer/MTP draft 仍使用调度器管理的 HBM 页。
  Indexer、MTP KV 和 MTP Index 通过 vLLM 原生 HBM prefix cache 复用。
  每组原生 prefix 块绑定 Target DDR 页，全部 TP worker 确认 Target 页可读后才能命中。
  请求结束归还请求引用，任一成员淘汰时解除整组绑定。活跃请求继续持有自己借用的 DDR 页。
- Decode 每 `kvaf_put_interval_steps` 轮统一收集请求的稳定完整块，每层组合并一次 Put。
  单后台线程/独立流直接读取 ABC，不复制 KV 到额外快照区。完成前保持 HBM 映射，完成后发布 DDR 地址。
  `kvaf_put_overlap_steps` 用于预留空间，不是定时等待；覆盖未提交槽位前才进行背压。
  仅允许一批在途 Put；未完成时跳过新窗口。Prefill、prefix 页发布及请求释放需要时会等待相关后台传输。
  卸载请求发布 DDR 地址后，仍可从 ABC 读取已提交页，直到写入即将复用相应环形页。
  `kvaf_verify_put=true` 诊断模式保持同步 Put，避免验证用 Get 与前台 Get 共享临时缓冲区。
- DDR 不足时淘汰未被使用的已完成缓存，等待所有 TP 的释放确认后复用空间。
  活跃请求占满预算时新请求等待；单请求自身无法容纳时明确报错。

## 验证与日志

先用同一个确定性短请求比较 KVAF 开关两种输出，再运行：

```bash
python scripts/benchmark.py --levels 1,2 --prefix-warmup
python scripts/benchmark.py --levels 2 --profile-decode --profile-decode-batch 2 --profile-decode-tokens 32
```

服务默认配置按需 profiler；HTTP `/start_profile` 才开始采集。
检查两请求均有 cached tokens，并存在共同 decode 窗口；仅 HTTP 成功不能证明并发或字节正确。
还应验证混合批次、请求结束后的重复命中、DDR 淘汰及相同请求的输出一致性。

- `KVAF connected`：建链完成；不代表模型 KV 已经传输。
- `KVAF first BatchPut`：区分 prefill/decode 首次写入。
- `KVAF decode Put`：约每五秒汇总后台整批耗时 `background_ms`（含生产事件等待）、
  主线程等待次数 `waits` 和累计 `wait_ms`，包含覆盖背压及 Prefill/归档/释放排空。
  这些是主机计时，不是纯设备 kernel 时间。用已有 decode profiling 对比 Put 窗口的 forward 空泡。
- `kvaf_verify_put=true`：每 worker 抽查两阶段各一个块，读回与 HBM 比较；会增加等待，测性能时关闭。
- `KVAF archive READY/HIT/RESTORED`：归档确认、命中、恢复；`KVAF DDR admission WAIT`：容量等待。
- `KVAF request released`：释放请求引用；`freed_pages=0` 可能表示仍被 prefix archive 引用。
- `KVAF LRU cumulative` 中的 `installed(+1/+2/older)` 按反馈到安装的轮次差累计，`reused` 表示沿用旧表的次数。
- `batch_get` 的 `KVAF hot miss summary` 每卡约五秒汇总一次，历史 token 按请求/轮去重，排除 ABC、padding 和短上下文旁路。
  LIFetchV2 在正常运行时仅回传槽号和错误状态，采集期间可以额外记录实际读取量。
  `layer_miss_pct` 是各层区间 miss 率的分位数；`request_round_miss_pct` 是各请求/轮跨层 miss 率的分位数。
  `overall_miss_pct` 按访问数量加权。四层组按物理层数计入统计，不等于 Get 调用次数。

原生日志写入连接时打印的 `kvaf_DP*_TP*_device*_pid*.log`；控制台保留 vLLM 风格摘要。

### 在时间线上查看 KVAF 数据量与带宽

首次安装或更新依赖时运行 `bash scripts/install_kvip.sh`。已安装上表两个提交时可直接采集。
要测融合路径，在启动脚本中设 `kvaf_decode_backend=li_fetch`，并保留 `kvaf_decode_prefetch_next_layer=true`。
以单机 DP4 为例，在同一个服务上可连续采集多个 BS。

```bash
python3 scripts/benchmark.py --no-varlen --data-parallel-size 4 --levels 1,16 \
    --profile-decode --profile-decode-tokens 128
python3 scripts/analyse_profiling_with_kvaf_bandwidth.py profiling/20261215_100000  # 替换为本次服务的目录
```

解析时保留服务目录下的 `kvaf_traffic_*.json` 和各卡的 `*_ascend_pt` 目录。没有已解析的 trace 时，
脚本会调用 torch_npu 解析。带宽字段直接写回各卡的 `ASCEND_PROFILER_OUTPUT/trace_view.json`，
用 Perfetto 打开该文件即可。压缩输入保留 `.json.gz` 格式。脚本先写临时文件，成功后原子替换。
旧版生成的 `trace_view_kvaf.json` 仅在与更新后的 JSON 内容逐字节一致时自动删除。

- FULL Decode 图按回放和层关联。V2 主层与每个预取层分别计数，四层打包 Get 按实际宽度计数。
  Prefill Get 和 BatchPut 按主机调用、线程和设备任务关联。
- `size(Byte)` 为 KV 有效载荷，不计协议开销。`effective_BW(GB/s)` 用载荷除以完整设备算子耗时。
- V2 的 `fetch_us` 从首个活跃核开始提交 READ 到最后一个核确认 CQ，包含中间的等待。
  `fetch_BW(GB/s)` 用同一载荷除以该窗口。带宽均按十进制 GB/s 计算。零读取和无法可靠计时的调用省略 Fetch 带宽。
- 仅采集期间回传 V2 计时，复用错误状态 D2H。每个 owner 增加 512 × 最大图 BS + 256 × 最大 Fetch 核数（字节）。
  停止采集后用 KVIP 校准核换算时钟。旧 trace 缺少对应的计数文件，无法反推真实流量。

新采集的 LIFetchV2 FULL Decode 图会自动打印按载荷分桶的阶段耗时和各 BPR 组的时间点，
并导出 `lifetch_v2_stages.csv`（逐卡、逐步、逐主层）和 `lifetch_v2_rounds.csv`（逐 BPR 组，从 0 编号）。
以首个有效 Score 分片开始为时间零点，ScoreEndDelta 是相邻有效组末次 Score 完成的间隔。
PostLast 表示所有 Q 完成 Post 写回、尚未等待 CQ 的时间点，可能晚于 FIFO 发布。
CQGap 是最后 CQ 减去 PostLast，可为负。Fetch 窗口包含等后续数据的时间，不能与 Score、Post 耗时相加。
详细采集会开启 KVIP 设备端时间线和完成同步，可能影响算子时延。旧采集无法补算阶段时间。

在服务目录下可只读汇总 FULL Decode，并按需追加 `--at-ns` 和时间线上一个或多个算子的原始起始时间戳（纳秒）。

```bash
python3 scripts/summarize_kvaf_bandwidth.py profiling/20261215_100000 | tee /tmp/kvaf-summary.log
```

汇总脚本优先读取 `trace_view.json` 或其压缩文件，也兼容旧版标注文件和 `ascend_pytorch_profiler_*.db`。
配合 `kvaf_traffic_*.json` 可在内存中补算带宽，汇总时不改写文件。`CHECK` 行的 `on_disk_BW`
表示所读文件本身是否含有带宽。时间戳允许 1 µs 的取整偏差，核对时优先看 `delta_ns=0` 的记录。

同一服务多次采集按时间分组，按 Target 图结束时间对齐已采集的 DP。图 BS 包含 padding。
每轮统计按单卡平均，带宽按有效载荷总量除以耗时总和计算。Fetch 包含在 V2 内，Gather 可与计算重叠。
`wait` 取主流 KV 拼接前的 EVENT WAIT，作为等待预取的估计值。

## 独立实验与减专家

带宽、路由/EID、1/2/4/8 卡并发、多 Runtime、不同 DDR/包大小等独立测试脚本及其单测
已保留到 `origin/codex/kvaf-bandwidth-tools`（基于 `cbcebefba` 的完整快照）。
当前服务分支不包含这些脚本；可在单独 checkout 中运行，避免切换正在运行的 editable 安装目录。
HTTP benchmark 和 vLLM 缓存策略集成回归测试保留。独立算子验证在 KVIP 仓库运行：

```bash
source third_party/KVIP/scripts/env.sh
python third_party/KVIP/tests/operators/lifetch/test_lifetch.py \
  --device 5 --kvaf-server 127.0.0.1:28885 \
  --batches 16 --history 131072 --resident 16384 --index-heads 32 \
  --intermediate-fetches 8 --miss-percent 10 --warmup 4 --iterations 20 --trace-rounds 3
```

`routed_experts=0` 为完整模型；正数仅加载前 N 个路由专家，支持 `glm_moe_dsa` 主模型和 MTP。
该调试功能改变输出，不可用于完整模型的精度/性能结论，也不是 KVAF 的必要依赖。

## 接入回归测试

`tests/ut/kvaf/` 覆盖缓存策略、DDR 布局、Prefill、反馈与传输；
`tests/ut/kvip/` 覆盖外部安装、backend 配置、层组候选和 SoC 适配。
算子内部正确性和性能测试由 KVIP 仓库维护。

```bash
pytest tests/ut/kvaf tests/ut/kvip
```

本次移出的传输实验及 Prefill 字节诊断保留在分支
`archive/kvaf-experiments-before-kvip-cleanup`，不属于服务安装依赖。

服务按 ACL Graph 的请求容量绑定 LIFetch。各图共用 KV、Index 和大块计算缓冲区，使用各自的输入及控制状态。

## Decode 逐层预取

设置 `kvaf_decode_prefetch_next_layer=true`，并启用 KVAF 和 URMA。
直接调用 `vllm serve` 时，在 `additional_config.kvaf_config` 设置
`"decode_prefetch_next_layer": true`。仅纯 decode 和主模型的 MTP 验证使用额外的索引共享。
BatchGet 和 LIFetchV2 均支持共享逻辑索引位置，各层仍读取自己的 KV。

启用 +1 时，BatchGet 和 LIFetchV2 的完整四层组直接从交错 HBM 按组写入同一 DDR session，Get 按层读取。
首层走所选的主通信后端，后续层通过 URMA AICPU Gather Read 预取，消费前等待设备 Event。

`bash scripts/install_kvip.sh` 构建所需的 KVAF 和 KVIP 产物。
兼容入口 `bash scripts/install_kvaf.sh --dual-runtime` 使用同一安装流程。
更新后使用新产物重启 CPU 服务。真实 NPU 图重放回归见
`tests/e2e/nightly/single_node/ops/singlecard_ops/test_kvaf_second_layer_prefetch.py`。

### Decode 通信后端

在 `scripts/start_vllm_server.sh` 设置 `kvaf_decode_backend` 和 `kvaf_transport_backend`，修改后重启服务。

| Decode 路径 | 可选通信后端 | 脚本默认 Auto 候选 |
| --- | --- | --- |
| `batch_get`（默认） | `auto`、`aiv_direct`、`ubmem_direct`、`aicpu_gather`、`aicpu_scatter`、`aiv_gather`、`aiv_scatter`、`aiv_gather_scatter` | 全部 7 种 |
| `li_fetch` | `auto`、`aiv_direct`、`aiv_gather` | 全部 2 种 |

旧名 `aiv`、`ubmem`、`gather_read`、`cpu_push_scatter` 分别映射到 `aiv_direct`、`ubmem_direct`、`aicpu_gather`、`aicpu_scatter`。固定配置和 Auto 候选均接受旧名。
例如固定融合 Gather 时设置 `kvaf_decode_backend=li_fetch` 和 `kvaf_transport_backend=aiv_gather`。
直接传入 JSON 时使用 `kvaf_config.transport_backend`，省略时默认 Direct。旧字段 `batch_get_backend` 仅对 BatchGet 生效，不能和新字段同时指定。

脚本默认 `kvaf_transport_backend=auto`。`kvaf_autotune_backends` 默认留空，测试该路径的全部候选。可设为 `aiv_direct,aicpu_gather` 恢复原 BatchGet 调优范围。
各卡以 5% miss 并发测量原生 Get，按抓图 BS 选择最慢卡平均耗时最低的后端。该指标只估算通信成本，不包含融合算子的 Score 和 Post。

主层选用 AIV Gather 时，它和跟随层的 AICPU Gather 在同一 DDR Region 上各自持有执行会话和工作区。
四层共用一次打包 Put，保留交错 HBM 和原有的地址发布方式。

### CPU 服务和大页

`bash scripts/start_cpu_services.sh thp` 使用 THP 和拓扑推导的 NUMA 绑定。
绑定结果见 `routes.tsv`，分配结果见各端口日志的 `DDR_ALLOCATED`。

可选参数 `--pin-cores 8` 将每个 CPU 服务限制在本 NUMA 节点的 8 个物理核上。
脚本从调用进程允许的 CPU 中优先选高编号核，按端口顺序分配，同一核的可用 SMT 线程归同一服务。
各服务的 CPU 集合互不重叠，其他进程仍可使用这些核。内存节点和 Gather 线程数保持不变。

```bash
# 新启动，分配结果见日志目录下的 affinity.log
bash scripts/start_cpu_services.sh thp --pin-cores 8

# 已有服务可在两次测试间在线调整，无需重启或重新分配 DDR
bash scripts/start_cpu_services.sh pin /tmp/kvaf-pages-thp-latest 8
# 恢复到该 NUMA 节点内调用进程允许的全部 CPU
bash scripts/start_cpu_services.sh pin /tmp/kvaf-pages-thp-latest numa
```

在线调整请使用启动 CPU 服务的仓库和 PID 命名空间。脚本先核对 `routes.tsv` 中各进程的
可执行文件和端口，再设置并检查每个线程的 CPU 亲和性。NUMA 节点未知或核数不足时会报错。

`bash scripts/start_cpu_services.sh thp /tmp/kvaf-huge --hugetlb-pages auto --hugetlb-size 32m`
按启动配置和本地路由计算显式大页预算，包含 DDR 和 Gather 工作区。
也可为 `--hugetlb-pages` 指定每服务页数。预留不足时退出。
停止使用实验页池的服务后，可用 `bash scripts/start_cpu_services.sh release-hugetlb`
释放全部空闲实验页池，或追加页大小和节点，例如 `32m 0 1 2 3`。
仅在这些页池专供实验的机器上执行默认释放命令。
