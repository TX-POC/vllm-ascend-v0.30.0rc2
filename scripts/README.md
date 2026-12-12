# KVAF 服务接入

当前支持单机 TP、Model Runner V1、GLM 的 block-128 packed C8 Target KV
（656 字节/token）、最多四个 decode query/request（含 MTP）。
已验证 TP8 基础路径，以及 TP1/DP8 图模式下的短、长输入。流水线并行和上下文并行未验证。

## 安装与启动

在服务容器中加载 CANN 环境，然后执行：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
bash scripts/install_kvip.sh
source third_party/KVIP/scripts/env.sh
```

安装脚本构建 KVAF、LIDU 和 URMA LIFetchV2。Put 和融合路径（`li_fetch`）固定使用 URMA。普通 Get 通过 `kvaf_batch_get_backend` 自动调优或手动选择。

`install_kvip.sh` 使用以下固定版本。

| 依赖 | 下载分支 | 固定提交 |
| --- | --- | --- |
| KVIP | `main` | `9c08e2842feb97b0672b309b37a34521daae4cd7` |
| KVAF | `main` | `54b5fd0b4703ed849467f357cfaca9f499236798` |

脚本将依赖下载到 `third_party/KVIP` 和 `third_party/KVAF`。已有相同提交的检出会复用，切换提交时会备份原目录。KVAF 补丁由 KVIP 构建入口应用。
`--source-only` 下载并准备两份源码。`--skip-kvaf-build` 仅适用于已按当前补丁构建的 KVAF。
`install_kvaf.sh` 转发到同一个安装流程。

CPU 服务启动方式不变；已有 UMDK 环境可指定 `KVAF_UMDK_ROOT`、`KVAF_URMA_LIBRARY`。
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
`batch_get` 使用 LI → LIDU → BatchGet；`li_fetch` 使用 KVIP 的 LI/预取 → Resolver →
Fetch 完成 → Index update，之后均调用现有 SFA。
融合路径 hot 容量还须按 256 对齐；实际形状限制由 KVIP 启动检查。

LRU 候选和 reserved-hot 元数据一起准备，各层组的 leader 执行融合调用，followers 复用映射。
Index update 消费融合输出的变更记录，不搬运 KV。Prefill 历史恢复复用 KVAF 原生 Get launcher，
通过 lease 共享连接和队列。库在 graph capture 前加载，forward 不进行编译。
融合统计计入实际 DDR 读取（含预取），不能解释为最终 TopK 的纯 miss 率。

切换 backend 时保持模型、容量、TP/DP 和图配置一致；重启服务后运行
`bash scripts/test_model_curl.sh` 比较短、长输出，重复运行验证 prefix-cache 命中。

## PD 混部时的 Prefill HBM 预算

长请求可以在每个 worker 的 Target 页池中固定划出一部分空间，跨 chunk 复用前缀。
DDR 继续保存完整页。Decode 仍按原来的 resident 阈值和 hot + ABC 策略执行。
该配置只适用于 KVAF V1 的共享页池，需要 `resident_threshold > 0` 和
`logical_history_to_target_ratio > 0`。开启跨请求复用还需要原生 APC 命中。

在 `scripts/start_vllm_server.sh` 顶部选择一项，重启服务生效。两个预算均为 0 时关闭。

```bash
kvaf_resident_threshold=32768
kvaf_logical_history_to_target_ratio=5
kvaf_hot_tokens=16384
kvaf_prefill_hbm_tokens=65536
kvaf_prefill_hbm_gib=0
```

直接启动 vLLM 时，在原有 `additional_config.kvaf_config` 中增加 `"prefill_hbm_tokens": 65536`。
也可单独设置 `"prefill_hbm_gib": 3.25`。token 数必须为 128 的整数倍。
GiB 按本卡实际 Target 层数向下取整为完整页，正数不足一页或同时设置两项会报错。
预算只包括可复用的 Target KV 数据，不含 staging、历史工作区、辅助 KV 和临时描述符。

### 如何确定 Decode batch

以启动日志 `KVAF finalized HBM pools` 中每个 worker 的 `Target usable pages` 为准。
这些页已经扣除 padding 页。设总数为 T，Prefill 预留 P 页，每条 offload 请求用 D 页。

- 一页字节数为 `128 × 656 × 本卡 Target 层数`。P 等于预算 token 数除以 128。
- D 等于 `(hot_tokens + ABC tokens) / 128`。
- 全部长请求的 Target 容量上限为 `floor((T - P) / D)`。若要支持 B 条长请求，
  Prefill 最多可留 `T - B × D` 页。混跑时，正在执行 Prefill 的长请求也占一个 D，
  短请求按其实际预留页数计费。约束还包括最大驻留请求必须能单独准入。
- 最终并发还受 `max_num_seqs`、Index/MTP HBM、DDR 和请求长度分布限制。
  查看 `KVAF Prefill HBM`、`Decode admission` 和 `Full-length decode` 三行日志，按最紧张的 rank 规划。
  预算过大时启动检查会给出当前池可接受的最大 token 数。即使 Prefill 空闲，保留区也不借给 Decode。

下表为换算示例。假设 T=2048，78 层，MTP3，hot=16384，ABC=640，D=133。
输入 130000、每 chunk 4096、冷启动 32 个 chunk。Get 为完整历史页的逻辑载荷，
未计协议开销、HBM 内复制和流水重叠。表中没有硬件实测数据。

| Prefill token 预算 | 预留页 | HBM GiB | 全部 offload 的 Target 并发上限 | 冷启动历史 Get GiB |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 15 | 96.81 |
| 32768 | 256 | 1.56 | 13 | 53.87 |
| 65536 | 512 | 3.12 | 11 | 23.42 |
| 98304 | 768 | 4.68 | 9 | 5.47 |
| 131072 | 1024 | 6.25 | 7 | 0 |

### 读取、淘汰与验证

1. 页池依次为保护页、请求准入页、共享 Prefill 页、原有 staging。只在最终分配时划分。
   每个 offload 请求优先保留从第 0 页起的前 P 个完整页。所有请求共享 P 页，按 LRU 替换。
   短请求沿用全量驻留路径。当前调度器每步只计算一个 prompt，其他 Decode 行独立执行。
2. 每个 chunk 继续从 staging 增量 Put。发布成功后把预算内的新增完整页拷入共享区。
   不完整尾页通过 ABC 续写。全命中且 HBM 单层布局时，SFA 直接用共享页和 staging 拼接的页表。
   交错布局或部分命中时，在历史工作区按逻辑位置组合 HBM 前缀和 DDR 后缀，TopK 编号保持不变。
3. 同一 worker 复用 APC 时，优先使用 HBM 副本。预算内缺页按组一次导入，超出预算的后缀按 chunk 回读。
   Decode 预热窗口与已缓存前缀重叠的部分直接从 HBM 复制。只要 DDR 原始页仍被请求或归档持有，
   HBM 副本就可以复用。最后一次 DDR 引用释放后，在 key 回收前失效。HBM 淘汰不删除 DDR 副本。
4. 比较预算 0、65536、131072 时固定模型、DP rank、输入、chunk 和 Decode 并发。
   用不同 cache salt 验证冷启动，用同一 salt、相同前缀和同一 rank 验证跨请求命中。
   测试接近 90% 命中时，可固定前 116992 个 token，替换余下 13008 个 token，按返回值核对实际命中长度。
5. 开启 DEBUG 后按请求汇总 `KVAF Prefill history`。每个 chunk 的 `hbm_hit_tokens`、
   `ddr_import_tokens`、`ddr_tail_tokens` 三项之和等于向下对齐的历史长度。
   `ddr_hot_seed_tokens` 是额外的热区导入。后面三项 DDR 读数合计乘以每 token 的 Target 字节数可估算流量。
   原生 `cached_tokens` 仅说明跳过了多少计算。性能测试还需记录 TTFT、TPOT、吞吐和实际运行中的 Decode 请求数。

```bash
pytest -q tests/ut/kvaf/test_prefill_hbm.py tests/ut/kvaf/test_prefix_cache.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_kvaf_prefill_hbm.py
python3 scripts/benchmark.py --base-url http://127.0.0.1:8080 \
  --data-parallel-size 8 --tensor-parallel-size 1 --input-tokens 130000 \
  --output-tokens 1024 --levels 1,4,8
```

第二条命令需要昇腾环境，用设备张量模拟 DDR 并检查组装后的 KV。第三条连接真实服务做容量压测，
按 [benchmark 说明](README_benchmark.md) 核对预热和并发设置。

## 数据与容量约定

- Prefill 使用分层 chunk 暂存区，稳定完整块 Put 到 DDR。开启驻留时，预算内的历史页优先从 HBM 读取。
  混合 Prefill/Decode 批次按请求分别处理。
- Decode 直接写入独立 hot 区的 ABC 尾部，不向旧 prefill 页镜像数据。
  历史 hot 容量为每请求每层 `kvaf_hot_tokens`，默认 8192。ABC 容量按
  `align128(384 + 最大每轮query数 × (put_interval_steps + put_overlap_steps))` 计算，
  默认周期 32 轮、重叠余量 8 轮，MTP3 时为 640 token。
  配置必须至少 8192 且按 128 对齐，并受原 LIDU 映射容量上限约束。
  当前是固定配额，不随实际并发动态均分。
- 共享页池模式下，长请求在 Prefill 阶段预热 prompt 尾部的完整页，进入 Decode 后按 LI/LIDU miss 从 DDR 补取。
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
  长度来自 MTP 修正后的已计算位置，未提交 ABC 不进入 LRU；LRU 异步反馈路径不变。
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
- `KVAF hot miss summary`：每卡约五秒汇总一次，历史 token 按请求/轮去重，排除 ABC、padding 和短上下文旁路。
  `layer_miss_pct` 是各层区间 miss 率的分位数；`request_round_miss_pct` 是各请求/轮跨层 miss 率的分位数。
  `overall_miss_pct` 按访问数量加权。四层组按物理层数计入统计，不等于 Get 调用次数。

原生日志写入连接时打印的 `kvaf_DP*_TP*_device*_pid*.log`；控制台保留 vLLM 风格摘要。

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

设置 `kvaf_decode_prefetch_next_layer=true`，并使用已启用的 KVAF BatchGet 和 URMA。
直接调用 `vllm serve` 时，在 `additional_config.kvaf_config` 设置
`"decode_prefetch_next_layer": true`。仅纯 decode 和主模型的 MTP 验证使用额外的索引共享。
共享逻辑索引位置，各层仍读取自己的 KV。LIFetch 暂不支持此组合。

四层组直接从交错 HBM 按组写入同一 DDR session，Get 按层读取。
首层走主 BatchGet backend，后续层通过 URMA AICPU Gather Read 预取，消费前等待设备 Event。

`bash scripts/install_kvip.sh` 构建所需的 KVAF 和 KVIP 产物。
兼容入口 `bash scripts/install_kvaf.sh --dual-runtime` 使用同一安装流程。
更新后使用新产物重启 CPU 服务。真实 NPU 图重放回归见
`tests/e2e/nightly/single_node/ops/singlecard_ops/test_kvaf_second_layer_prefetch.py`。

### 主 BatchGet backend 自动选择

启动脚本默认 `kvaf_batch_get_backend=auto`。各卡并发测试同一个候选 backend，
按实际抓图的 BS 固定 5% miss 测量，每个 BS 选最慢卡耗时最低的 backend。
启动脚本默认 `kvaf_autotune_backends="aiv,gather_read"`，可按部署环境调整候选列表。
留空时测试全部四种，包括 `ubmem`。直接设置 `kvaf_batch_get_backend` 可固定主路径。
启用 +1 时，预取固定使用 `gather_read`。

### CPU 服务和大页

`bash scripts/start_cpu_services.sh thp` 使用 THP 和拓扑推导的 NUMA 绑定。
绑定结果见 `routes.tsv`，分配结果见各端口日志的 `DDR_ALLOCATED`。

`bash scripts/start_cpu_services.sh thp /tmp/kvaf-huge --hugetlb-pages auto --hugetlb-size 32m`
按启动配置和本地路由计算显式大页预算，包含 DDR 和 Gather 工作区。
也可为 `--hugetlb-pages` 指定每服务页数。预留不足时退出。
停止使用实验页池的服务后，可用 `bash scripts/start_cpu_services.sh release-hugetlb`
释放全部空闲实验页池，或追加页大小和节点，例如 `32m 0 1 2 3`。
仅在这些页池专供实验的机器上执行默认释放命令。
