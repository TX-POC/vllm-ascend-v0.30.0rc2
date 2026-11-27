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

一次运行安装脚本即可构建 URMA 和 UBmem。脚本先构建支持两种传输的 KVAF、LIDU 和 UBmem LIFetch，再用同一份 KVAF 构建 URMA LIFetch。

两个安装入口使用同一组固定版本：

| 依赖 | 下载分支 | 固定提交 |
| --- | --- | --- |
| KVIP | `main` | `d6cfd392f722dd3f96ef6e05175f503aac511dbb` |
| KVAF | `main` | `813f1750a50b7e6c92d5f5397f2fbc05befef6da` |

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
Fetch 完成 → Index update，之后均调用现有 SFA。`kvaf_intermediate_fetches=8` 配置预取窗口数。
融合路径 hot 容量还须按 256 对齐；实际形状限制由 KVIP 启动检查。

LRU 候选和 reserved-hot 元数据一起准备，各层组的 leader 执行融合调用，followers 复用映射。
Index update 消费融合输出的变更记录，不搬运 KV。Prefill 历史恢复复用 KVAF 原生 Get launcher，
通过 lease 共享连接和队列。库在 graph capture 前加载，forward 不进行编译。
融合统计计入实际 DDR 读取（含预取），不能解释为最终 TopK 的纯 miss 率。

切换 backend 时保持模型、容量、TP/DP 和图配置一致；重启服务后运行
`bash scripts/test_model_curl.sh` 比较短、长输出，重复运行验证 prefix-cache 命中。

## 数据与容量约定

- Prefill 使用分层 chunk 暂存区，稳定完整块 Put 到 DDR；历史按请求/层组/chunk
  获取一次，四层共享 LI 的组一起读取。混合 prefill/decode 批次按请求分别处理。
- Decode 直接写入独立 hot 区的 ABC 尾部，不向旧 prefill 页镜像数据。
  历史 hot 容量为每请求每层 `kvaf_hot_tokens`，默认 8192。ABC 容量按
  `align128(384 + 最大每轮query数 × (put_interval_steps + put_overlap_steps))` 计算，
  默认周期 32 轮、重叠余量 8 轮，MTP3 时为 640 token。
  配置必须至少 8192 且按 128 对齐，并受原 LIDU 映射容量上限约束。
  当前是固定配额，不随实际并发动态均分。
- 长请求进入 decode 时历史 hot 区为空，按 LI/LIDU miss 从 DDR 填充；prefill 不预热历史 hot。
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

## 可选的 Decode 共享索引与逐层预取

新增优化均需显式配置。通用 `start_vllm_server.sh` 顶部提供以下字段对应的 `kvaf_` 配置项，
默认值保留原启动行为，不默认开启优化，也不增加个人 profiler 包装入口。
直接使用 `vllm serve` 时，在现有 `--additional-config` 的 `kvaf_config` 中追加对应字段，
保留已有连接和容量参数。

| 配置 | 默认值 | 含义 |
| --- | --- | --- |
| `decode_index_share_group_size` | `1` | `1` 保留模型原有索引规则；`4` 在纯 decode 的组内复用首层 Top-K |
| `decode_prefetch_second_layer` | `false` | 兼容旧名称；开启后逐层预取下一层，执行 1→2、2→3、3→4 |
| `physical_group_size` | `4` | DDR 存储和 Get 的物理分组；`1` 表示各层独立 |
| `hbm_group_size` | `null` | 默认跟随 DDR；`4` 可在 DDR 单层时保留四层交错 HBM |
| `dual_runtime` | `false` | 组首层使用 AIV，后三层使用官方 AICPU runtime |

原有四层打包路径不需要新增配置。GLM 原生索引共享仍然保留；
`decode_index_share_group_size=1` 不会关闭模型本身的共享规则。

逐层 AICPU 预取使用以下配置：

```json
{
  "decode_backend": "batch_get",
  "transport": "urma",
  "physical_group_size": 1,
  "hbm_group_size": 4,
  "decode_index_share_group_size": 4,
  "decode_prefetch_second_layer": true,
  "dual_runtime": true
}
```

这些字段属于 `kvaf_config`，不能替换完整的 `--additional-config`。不支持的组合在启动时拒绝。
使用通用启动脚本时，将 `kvaf_physical_group_size=1`、`kvaf_hbm_group_size=4`、
`kvaf_decode_index_share_group_size=4`、`kvaf_decode_prefetch_second_layer=true`、
`kvaf_dual_runtime=true`，并保持 `kvaf_decode_backend=batch_get`、`kvaf_transport=urma`。
`li_fetch` 与该共享计划、交错 HBM 和双 runtime 的组合尚未实现，不能同时开启。

共享的是历史位置，各层仍读取自己的 KV。GLM 前导独立层保持独立，后续按模型的原生共享段绑定。
仅纯 decode 和主模型的 MTP 验证参与额外共享；prefill、混合批次、MTP draft 保留原有选择规则。
原本逐层独立选择索引的模型开启共享后会改变注意力选择，需验证生成质量。

原生共享组只执行一次 LIDU，后三层通过预先创建的地址表视图复用计划。
下一层 Get 与当前层 SFA 重叠，在下一层消费前通过设备 event 等待；不强制在 MoE 前等待。
DDR 拆为单层也影响原有 prefill Get/Put 的分组；Put 仍按 128-token 完整块提交。
HBM 四层交错时，会打包选中的完整层块后 Put，需评估打包成本和 prefill 性能。

### 安装与依赖

双 runtime 使用独立安装入口：

```bash
bash scripts/install_kvaf.sh --dual-runtime
```

此入口使用上表相同的固定版本，构建官方 KVAF 的 CPU/NPU/AICPU 产物，并仅构建 KVIP 的 LIDU。
旧 checkout、修改和构建产物在替换前保存在同级备份目录。
与 base 一样应用 KVIP 维护的 `kvaf-aiv-direct-get-capacity.patch`，放宽 AIV Direct Get 的描述符容量检查；
不新增本项目维护的 SDK 补丁，也不应用 LIFetch 补丁。构建后检查源码没有超出预期补丁的变化。
相同固定版本且仅包含该容量补丁的 SDK 检出可重复使用；其他本地修改仍先备份再替换。
编译器包装补充 `-include cstdio`。需要服务使用的 Python >=3.12 和配套 CANN/A5 环境。
它不构建 LIFetch；不要与全量 KVIP 安装流程交替执行。
安装后重启 vLLM；如果 SDK 版本发生变化，也需对齐 CPU 服务版本。
两端均已使用上述固定版本、仅补上 AIV 容量补丁时，无需更新远端 CPU 服务。
已安装双 runtime 且仅更新 Python 代码时，重启 vLLM 即可。
统一 SDK 的同步 BatchPut 会释放 GIL，服务继续使用后台成块批量 Put，不依赖旧的能力标记。

### 日志与验证

沿用 base 的 `vllm` logger、handler、格式和日志级别，不改全局日志初始化。
每个 worker 初始化时输出一条 `KVAF resident layout` INFO，报告实际 DDR/HBM 分组及缓存视图。
拓扑和 runtime 分配明细使用 DEBUG，不逐层或逐 token 打印 INFO；既有命中率/Put 汇总维持节流。
排查时使用原生日志级别配置；原生 SDK stderr 和初始化异常栈保存在 base 已有的诊断文件中。

CPU 回归覆盖默认关闭、布局、共享计划、prefill/前缀恢复、MTP 输入和 stream/event 顺序。
真实 NPU 验证入口保留在 `tests/e2e/nightly/single_node/ops/singlecard_ops/`：

- `test_kvaf_second_layer_prefetch.py`：索引复用的 eager/图重放、逐层依赖及实际 LIDU 准备路径。
- `check_kvaf_dual_runtime.py`：双 DDR、官方 Get/Put、分块图重放及捕获多图但只重放其中一张。

状态检查允许整张捕获图尚未使用；部分 Get 已重放、部分未重放仍视为异常。
关闭时先检查真实设备错误，再释放未使用的 AICPU 图节点；不改变 base 的 AIV 释放规则。

当前固定 SDK 版本的单次 AICPU Get 最多 65536 条；固定容量超出时，设备 Sub/Clamp 产生分块数量并录入图。
这些单算子检查不能替代实际模型输出一致性、完整整图重放和端到端 TPOT 验证。
服务 profiler 继续使用既有 `benchmark.py --profile-decode`，参数见 `README_benchmark.md`。
