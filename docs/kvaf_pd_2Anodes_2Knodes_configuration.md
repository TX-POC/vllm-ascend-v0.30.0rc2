# KVAF PD 分离 2A+2K 安装部署说明

模型为 GLM5.3 W4A4C8。两台 950DT 负责 P/D，两台鲲鹏提供 DDR。启动脚本沿用每个 D worker 独占一个 K 服务端口的直连配置。

## 1. 拓扑与版本

| 角色 | 主机和环境 | 并行或服务参数 |
| --- | --- | --- |
| P | `141.62.38.12` 的昇腾容器 | TP1 / DP8 / EP8，异步调度，Target `FULL_DECODE_ONLY`，HTTP `8100` |
| D | `141.62.38.24` 的昇腾容器 | TP1 / DP8 / EP8，异步调度，Target `FULL_DECODE_ONLY`，HTTP `8200` |
| K1 | `141.62.38.71` 宿主机 | CPU 服务 `38997`、`38999`、`38995`、`38996` |
| K2 | `141.62.38.73` 宿主机 | CPU 服务 `38997`、`38999`、`38995`、`38996` |
| Proxy | P 容器 | `141.62.38.12:8000` |

| D 物理 NPU | K IP | 按卡号依次对应的端口 |
| --- | --- | --- |
| 0–3 | `141.62.38.73` | `38995`、`38999`、`38996`、`38997` |
| 4–7 | `141.62.38.71` | `38996`、`38997`、`38995`、`38999` |

`cpu_addresses` 按物理卡号查找。D 每 worker 配置 `256 GiB` DDR，单台 K 四个端点合计约 `1 TiB`，另需预留系统和 SDK 开销。启动前按实际 NUMA 绑定核对可用容量。如果现有 K 仍监听 `289xx`，请按实际端口修改 D 的八条映射。

| 依赖 | 正式来源 | 本轮固定提交 |
| --- | --- | --- |
| KVAF | `TX-POC/KVAF-Develop/main` | `5d3efdf3ff6fb9ab6a4d70164a92b3398cae51d2` |
| KVIP | `TX-POC/KVAF-KVIP/main` | `98e485a209d8329bdd626ac6b15143a782483f73` |

## 2. 获取框架源码

P、D 和两台 K 使用同一份框架分支。以下以 `/home/c00612283/kvaf_vllm_ascend` 为部署根目录，框架与外部依赖放在同一级。

```bash
mkdir -p /home/c00612283/kvaf_vllm_ascend
cd /home/c00612283/kvaf_vllm_ascend
git clone --branch v0.30.0rc2-develop https://github.com/TX-POC/vllm-ascend-v0.30.0rc2.git
cd vllm-ascend-v0.30.0rc2
git log -1 --oneline
```

已有 checkout 时在框架根目录执行 `git pull --ff-only origin v0.30.0rc2-develop`，先确认 P、D 和 Proxy 都使用这个目录。容器内需要核对实际挂载路径和启动进程的脚本路径。

## 3. 编译安装

### P/D 容器

使用当前镜像配套的 vLLM、torch、torch_npu 和 ATB。首次部署时在各自容器的框架根目录执行对应的构建命令。

| 容器 | 构建命令 | 启动脚本加载的环境文件 |
| --- | --- | --- |
| P，默认 | `bash scripts/build_kvaf_pd.sh p` | `../kvaf-pd-6fdc05b01/env-p.sh` |
| P，启用本地 DDR 前缀缓存 | `bash scripts/build_kvaf_pd.sh p --with-lmcache` | 同一 `env-p.sh`，额外包含 LMCache 的 Python 路径 |
| D | `bash scripts/build_kvaf_pd.sh d` | `../kvaf-pd-6fdc05b01/env-d.sh` |

P 的两条命令按需选一条。需要本地 DDR 时先看 [LMCache 安装与启用](#lmcache-安装与启用)。
后续重新构建 P 时也要带 `--with-lmcache`，普通构建会重写 `env-p.sh`。

看到 `A_BUILD_OK` 后核对环境文件路径。已有匹配的构建产物和环境文件时可直接启动。
从旧版升级时在 P、D 分别执行上表命令，避免旧版 KVIP Python 和算子库混用。
使用自维护启动脚本时同步修改 `source` 的环境路径。若 K 服务已采用上表的 KVAF 版本，本次更新无需重编 K。
使用自定义 SDK 和 KVIP 目录时，也可以单独运行以下底层构建命令。
此方式需将启动脚本中加载 `env-p.sh` 或 `env-d.sh` 的整行替换为对应构建输出的路径设置。

```bash
export KVAF_PD_PYTHON=/usr/local/python3.12.13/bin/python3
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.0
export KVAF_PD_SDK_ROOT="$PWD/../KVAF"
export KVAF_PD_KVIP_ROOT="$PWD/../KVIP"
bash scripts/build_kvaf_pd_a.sh --full --with-decode-kernels --with-lifetch --with-gather-deadline
```

`--full` 安装框架并构建配套 SDK，成功时输出 `PD_SDK_IMPORT_OK` 和 `PD_SOURCE_INSTALL_OK`。只重建 SDK 和 KVIP 时使用 `--sdk-only`，成功时输出 `PD_SDK_IMPORT_OK`。
给定匹配的本地 vLLM 源码时，`--full` 也可加 `--vllm-source /path/to/vllm`。
上例显式指定两个目录。目录缺失时会检出固定提交，已有目录版本不符时停止。
若没有设置两个目录，`--with-decode-kernels` 使用框架同级的 `KVAF-pd-decode` 和
`KVIP-pd-decode`，启动时需使用脚本末尾打印的路径。该选项安装 CANN AICPU 包，
用于 AICPU Gather、Scatter 和 AICPU HBM WRITE。当前 D 模板的逐层预取和恢复读取需要 AICPU GatherRead。

默认 TP1 模板中 P、D 均启用 DeepGEMM MegaMoE 和 GLM53 Hybrid SFA。P 切换到 TP8 时使用原生 QSFA。首次使用时在两侧分别执行
`bash scripts/install_dg_megamoe.sh`，已有匹配的 W4A4 构建可直接复用。P 采用高吞吐模式，D 采用低时延模式。

PD 与混布共用 KVIP。PD 构建入口校验上表的两份源码，使用支持 HBM READ/WRITE 和并行 Pull 的
KVAF-Develop，调用 KVIP 原生构建函数生成 LIDU、LIFetchV2 Direct 和 AIV Gather。
`scripts/install_kvip.sh` 的默认入口服务于混布，使用 [混布版本表](../scripts/README.md)
中的 KVAF。两个默认构建流程都无需修改依赖源码。建议两种部署各用独立的 KVIP 工作目录，
避免 `build/dependencies.json` 指向另一套 SDK。

Boost 使用 `BOOST_INCLUDEDIR`、`BOOST_ROOT` 或系统开发头文件。离线时可在框架同级目录放置官方 `boost_1_83_0.tar.gz`，也可用 `KVAF_PD_BOOST_ARCHIVE` 指定归档。
历史版本有补丁或未跟踪文件时请使用新目录构建，新 SDK 已包含设备头文件，可省略 `--remove-stale-headers`。
首次编译框架还需要 CATLASS、makeself、Abseil 和 Protobuf。离线环境应提前准备相同版本的本地依赖。

#### 在新服务容器中准备依赖

在实际运行 vLLM 的容器内挂载源码和构建目录。先进入框架仓库，用同一个 Python
检查容器里已安装的 vLLM 和 Ascend 依赖：

```bash
cd /home/c00612283/kvaf_vllm_ascend/vllm-ascend-v0.30.0rc2
export KVAF_PD_PYTHON=/usr/local/python3.12.13/bin/python3
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.0
"$KVAF_PD_PYTHON" -c 'import sys, torch, torch_npu, vllm; print(sys.executable, vllm.__version__)'
```

如果镜像使用其他 Python 路径，将 `KVAF_PD_PYTHON` 指向该解释器。
缺少 Boost 开发包时，可从已完成构建的服务器复制官方压缩包，也可在容器内下载：

```bash
curl -fL --retry 3 \
  https://archives.boost.io/release/1.83.0/source/boost_1_83_0.tar.gz \
  -o ../boost_1_83_0.tar.gz
```

脚本发现没有可用头文件时，会校验归档 SHA256 并解压到同级
`build-deps/boost-1.83/include`。如果已经复制了解压后的头文件，可直接设置
`BOOST_INCLUDEDIR` 为包含 `boost/property_tree/json_parser.hpp` 的 include 目录。

`--full` 会编译框架扩展。首次构建可以预先拉取 CATLASS：

```bash
git submodule update --init -- csrc/third_party/catlass
git submodule status -- csrc/third_party/catlass
```

如果容器经代理下载时出现 `self-signed certificate in certificate chain`，
将可信 CA 证书包挂载进容器，用 `curl --cacert` 下载归档，或为 Git 设置
`GIT_SSL_CAINFO` 后重试子模块拉取。也可从能访问远端的机器准备文件。
复制 CATLASS 源码前，使用 `git ls-tree HEAD csrc/third_party/catlass`
核对来源目录的提交与框架记录一致。

### K1/K2 宿主机

两台 K 使用同一 KVAF SHA 构建 CPU 服务。首次构建前检出 KVAF 到框架同级。按宿主机的 UMDK 安装位置填写头文件和 `liburma` 路径：

```bash
cd /home/c00612283/kvaf_vllm_ascend
git clone --branch main https://github.com/TX-POC/KVAF-Develop.git KVAF
git -C KVAF switch --detach 5d3efdf3ff6fb9ab6a4d70164a92b3398cae51d2
cd vllm-ascend-v0.30.0rc2
bash examples/disaggregated_prefill_v1/kvaf_2a_2k/build_k.sh \
  -DKVAF_URMA_INCLUDE_DIR=/usr/include/ub/umdk/urma \
  -DKVAF_URMA_LIBRARY=/usr/lib64/liburma.so
ldd ../KVAF/build-hostcpu-k/runtime/kvaf_cpu_service
```

用 `ldd` 确认 `liburma` 和它依赖的 `liburma_common` 等库都能解析。P/D 和 K1/K2 统一切换到按本节锁定提交重建的产物。开启跨层 Pull 时，D 启动会检查 K 是否支持在同一 DDR 区域并行写入互不重叠的地址。切换前先排空请求并停止 P/D，再重启 K 服务，随后启动 D 和 P。K 重启后旧 DDR ticket 会失效。

## 4. 启动顺序

从框架检出目录执行。每个 P/D 容器终端先加载 CANN 和 ATB 环境。
两份脚本按第 2 节的固定部署路径进入框架目录，分别加载 `env-p.sh` 和 `env-d.sh`。缺少文件时启动会停止。
迁移目录时，直接修改脚本开头的 `root` 和 `source` 路径，并核对 D 的 Profiling 目录。

| 顺序 | 执行位置 | 命令 |
| --- | --- | --- |
| 1 | K1 和 K2 宿主机 | 按下节启动每台 K 的四个端点 |
| 2 | D 容器 | `bash scripts/d_start.sh` |
| 3 | P 容器 | `bash scripts/p_start.sh` |
| 4 | P 容器，另一终端 | `bash examples/disaggregated_prefill_v1/kvaf_2a_2k/proxy_start.sh` |
| 5 | 能访问 Proxy 的终端 | 按第 5 节选择普通冒烟或同步 Decode 压测 |

- 两台 K 各确认四个服务均在监听后启动 D。D 的 `initialization_coordinator` 默认留空，直接向映射的 K 端点初始化。
- 两端均开启请求级传输，使用 NPU Push 和跨层 CPU Pull。P 完成 Prefill 后发送，使用连续源内存池、
  AIV WRITE、每批最多 4 条请求、Target 单次上限 40 MiB。D 由组合开关启用 CPU Pull 流水线与计算优先。
- 两端均加载 `kvaf_pd_transfer_stats_connector`，请求采集由 `scripts/kvaf_pd_performance.json` 控制，默认关闭。
  P 的 Profiling 输出目录为 `./vllm_profile`，D 为 `/home/c00612283/d_decode_profile`。
- D 就绪后，P 需要访问 D `31000`～`31007` 和 SDK ticket 返回的动态 HBM 端口。P/D 还需能访问对应 K 的业务端口及 UB 数据面。
- 跨机 NPU Pull 默认从 HCCL rootinfo 选择 CLOS EID。启动时核对 P/D 容器里的 rootinfo 和宿主机 boot ID，以及 K 日志中的候选设备是否符合实际 CPU 绑定。
- P 和 D 的 `max-num-batched-tokens` 分别为 4096 和 384，`max-num-seqs` 分别为 16 和 12，
  `renderer-num-workers` 分别为 2 和 8。两侧均为单 API 进程，`gpu-memory-utilization=0.95`，
  `max-model-len=133120`。P 使用 MTP1，D 使用 MTP3。
- P 已启用 `--enable-prefix-caching`。
  使用 MTP1 eager、`enable_dsa_cp=false` 和 `c8_enable_reshape_optim=false`，D 保持 `--no-enable-prefix-caching`。
  P 在发送收尾后登记可复用的完整 block。需要 MTP 和可跳过 MTP 的请求使用各自的前缀缓存范围，
  MTP 命中会多留一个 block 给 Prefill 重算，以校验移位后的输入。每个新 D 请求仍从 block 0 接收完整 KV。
  可用 `--repeat-prompt --warmup-rounds 1` 做命中测试，核对各 P Rank 的 prefix cache hit 和实际 Prefill token 数。
  建议先用单 P DP 验证命中，多 DP 测试时只有路由到同一份 P 缓存才会复用。
- `decode_endpoints` 由 D 的实际监听端口决定。P 改为 DP2 时，只要 D 仍为 DP8，就继续列出 `31000`～`31007`。P/D 两端的 `source_tp0_only` 必须一致。
- P、D、Proxy 前台运行。D／P 各自使用 `curl --fail --noproxy '*' --max-time 5 http://本机IP:端口/health` 确认就绪。Proxy 脚本复查两端再监听 `8000`。
- A 侧 Python、SDK、KVIP 路径以对应环境文件中的设置为准。模型路径可通过 `KVAF_PD_MODEL` 指定。K 侧用 `KVAF_PD_K_BUILD_DIR`、`KVAF_PD_K_PYTHON`、`KVAF_PD_K_LOG_DIR`。

### D 侧计算优化

D 与混部使用相同的 SFA、MLA Prolog 和 LIFetchV2 计算实现。脚本继续启用 GLM53 Hybrid、
MTP 和 DeepGEMM MegaMoE。新增的 MLA Prolog 优化与 OProj 预取默认关闭，可独立测试。

| D 侧运行方式 | 命令 |
| --- | --- |
| 原有计算配置 | `bash scripts/d_start.sh` |
| 仅 MLA Prolog 优化 | `bash scripts/d_start.sh --mla-prolog-v3-opt` |
| 仅 OProj 预取 | `VLLM_ASCEND_ENABLE_OPROJ_PREFETCH=1 bash scripts/d_start.sh` |
| 同时开启 | `VLLM_ASCEND_ENABLE_OPROJ_PREFETCH=1 bash scripts/d_start.sh --mla-prolog-v3-opt` |

- 上表假设未提前导出预取变量。要显式关闭两项，执行
  `VLLM_ASCEND_ENABLE_OPROJ_PREFETCH=0 bash scripts/d_start.sh --no-mla-prolog-v3-opt`。
- MLA 开启时要求 TP1、DSA CP 关闭。D 启动前使用同一 Python 在逻辑卡 0 预检，超时 900 秒。
  预检成功后才设置 `--additional-config` 顶层 `enable_mla_prolog_v3_opt=true`，保留已有的
  `enable_mlapo`。预检不通过沿用原算子。上游验证环境为 CANN 9.2.1，在 9.2.0 环境以实际预检结果为准。
  检查 `MLA950 route=MlaPrologV3Opt T=...` 确认命中。T 为本步补齐后的行数，支持 4 到 128 的 4 的倍数。
  D 每卡 12 条请求、MTP3 时，未额外补齐的满批对应 48 行，可使用 MM4 优化，MM3 优化要求 T 大于 64。
- OProj 通过旁路流预取输出投影权重。`VLLM_ASCEND_OPROJ_PREFETCH_MIB` 默认每层 30 MiB，
  与 `decode_prefetch_next_layer` 的 KV 预取独立。修改后重启 D 并重新捕图，检查
  `SFA decode OProj CMO prefetch enabled` 及实际设备任务。
- 走 Proxy 测量时在 D 单独采集 profiling。导出后可用
  `python3 scripts/mla950/timing.py /path/to/trace.json --out /tmp/mla950 --require opt` 核对单卡任务。
  详见 [MLA950 预检与对照测试](../scripts/mla950/README.md)。

### 长上下文容量与请求级传输

LIFetchV2 的最大总长度为 1048576 token。脚本默认仍为 133120。使用 1024K 时将
`scripts/p_start.sh` 和 `scripts/d_start.sh` 的 `--max-model-len` 同时设为 `1048576`，
确认模型位置编码、框架长度校验及压测工具的输入上限。预留 1024 个输出 token 时，
经过模板处理的输入最多 1047552 个 token。可先验证 524288 和 524289 两个边界，再增加到满长。

- **传输控制**　使用 `request_level_transfer=true` 时，P 和 D 在 Hello 中协商
  `plan_transfer_fragments_v1`。P 启动日志中的 `plan_fragment_peers` 表示支持扩展的 D 端点数。
  以 79 个条目为例，208257 token 起保守预算超过 16 MiB。
  支持扩展的两端仍优先复用相同的 Block Table 和布局，只有实际编码超过 16 MiB 的 Plan 请求或回复
  才按 16 MiB 分帧，单向总上限 128 MiB。D 校验 RPC 编号、片序、长度以及分片和整体的 CRC 后才处理
  完整计划。每次传输仍只有一组请求级完成通知和确认。旧 D 不支持扩展且配置预算超限时，P 启动报错。
  逐层传输和普通控制消息保持原协议。
- **CPU Pull**　每次最多 4096 段。以 1047552 token、每个完整 Block 一段为例，每层有 8184 段，
  按 4096 和 4088 分批。已拆批的层会跳过跨层合并，`cpu_pull_batch_layers=4` 也遵守该限制。
- **D 侧 DDR 准入**　当 DDR 容不下 `max_num_seqs` 条最长请求时，Scheduler 在 Block 分配前
  按请求长度和输出上限检查主 KV 容量，分配成功才记账。短请求直推不占 DDR，非直推常驻请求
  计入需要暂存的完整输入页。卸载请求计入完整历史页和抢占恢复预留，MTP 未确认行不计费。
  余量不足时请求等待，单条需求超过整池容量时明确报错。完成或取消清理后释放配额。
- **容量示例**　78 个 Target 层、每 128 token 一页、每 token 656 B，按 4096 B 对齐后每层每页
  84 KiB。满长 8192 页约需 51.19 GiB DDR。每 D Worker 256 GiB 理论上限为 5 条满长请求。
  P 若保存 78 层完整主 KV，仅有效载荷约 49.97 GiB。实测前还需核对模型、Indexer、MTP、
  图工作区与 D 侧缓存容量。同步 Decode 压测要求同批全部就绪，请将每卡批次限制在实际可用容量内。

### D 侧精简配置

`scripts/d_start.sh` 已配置以下 14 项。P、D 均使用 `request_level_transfer=true`，
P 显式设置 `source_tp0_only=false`，D 使用相同的默认值。下文各特性的源码默认值指未配置时的行为，
实际启动值以两份脚本和组合开关展开结果为准。迁移自定义脚本时整体替换 D 的 `kv_connector_extra_config`。

```json
{
  "request_level_transfer": true,
  "optimize_cpu_pull_pipeline": true,
  "cpu_pull_prepare_depth": 2,
  "cpu_pull_reserve_batch_layers": 8,
  "cpu_pull_publish_batch_layers": 16,
  "optimize_first_token_replay": true,
  "optimize_replay_tail_push": true,
  "optimize_pd_recovery_get": true,
  "optimize_decode_metadata": true,
  "optimize_pd_decode_pipeline": true,
  "optimize_mtp_pipeline": true,
  "optimize_decode_transfer_balance": true,
  "put_stagger_groups": 1,
  "timeout": 600
}
```

示例使用本地 DP8、TP1、单 API 进程（`--api-server-count 1`）、内部 MP 调度、
异步调度、D 端 eager MTP3、Target 的 `FULL_DECODE_ONLY` 图、FP8 主 KV 和索引 KV。
在 `--additional-config` 的 `kvaf_config` 保留 `enabled=true`、`build_dir`、DDR 容量和
`cpu_addresses`。使用 `decode_backend="li_fetch"`、`transport_backend="aiv_direct"`、
`hot_tokens=16384`、`hbm_group_size=4`、`decode_prefetch_next_layer=true`、`verify_put=false`。
若采用 BatchGet，移除 `optimize_pd_recovery_get`。实际模型、图和 MTP 的适用条件仍由原路径校验。

**切换存储模式**时只改 `kvaf_config`，上述 14 项保持不变。

| 存储方式 | `resident_threshold` | `logical_history_to_target_ratio` | 组合开关的行为 |
| --- | ---: | ---: | --- |
| 固定槽，所有请求走卸载策略 | 0 | 0 | 使用基础元数据复用，关闭常驻直推、常驻回放、短上下文回放及增量元数据 |
| 短请求常驻，长请求卸载 | 32768 | 5 | 启用常驻直推、常驻回放和增量元数据。LIFetchV2 可回放不足 2048 个历史 token 的常驻请求 |

省略容量比时，框架按阈值是否为正分别取 5 或 0。阈值按
`min(输入 token 数 + max_tokens, max_model_len)` 判断，固定槽也允许不同长度的请求。
如果从旧脚本迁移，删除被组合项取代的显式子项，特别是要求正阈值的四项。
保留的显式值优先，新旧设置违反依赖会在初始化时报错。

**展开规则**只在 D 初始化阶段生效。两个新组合开关均为布尔值，默认关闭。
至少一个为 `true` 时，框架还会为下表中显式选用的计算优化和错峰参数补齐缺省项。
两者都关闭或省略时，所有旧参数继续独立生效。

| 参数 | 自动补齐的配置和限制 |
| --- | --- |
| `optimize_cpu_pull_pipeline` | 启用 `optimize_push_receive`、`optimize_push_control`、`optimize_cpu_pull`、`final_contribution_fast_path`、`optimize_push_retire`、`decode_priority_pull`、`decode_compute_priority`、`optimize_cpu_pull_prepare`、`optimize_cpu_pull_publish`。正阈值下还启用 `optimize_resident_direct_push`。 |
| 请求级 CPU Pull | 额外启用 `optimize_cpu_pull_lane`、`optimize_cpu_pull_fence_elision` 和 `optimize_cpu_pull_deferred_publish`。准备深度为 1～4，默认 1。DDR 预留和地址发布批量均按层计，默认分别为 1、8。示例中的 2、8、16 可独立调节。 |
| `optimize_first_token_replay` | 启用 `first_token_sparse_get`、`optimize_decode_replay`、`optimize_replay_graph`、`optimize_replay_directory`。正阈值下启用 `optimize_resident_replay_graph`。同时启用常驻直推和 LIFetchV2 时再开启 `optimize_short_resident_replay`。 |
| `optimize_decode_metadata` | 正阈值下补齐 `optimize_decode_metadata_delta`。显式设该子项为 `false` 可只保留基础复用。 |
| `optimize_pd_decode_pipeline` | 补齐 `optimize_decode_buffers`，预分配反馈缓冲。可显式关闭该子项以对比锁页内存占用。 |
| `optimize_mtp_pipeline` | 补齐 `optimize_mtp_launch`、`optimize_mtp_step`、`optimize_mtp_continuity`。已启用回放图时补齐 `optimize_mtp_replay_launch`。 |
| `put_stagger_groups` | 显式指定组数时补齐 `optimize_put_stagger=true`。1 表示只跨 DP 错峰。要关闭可移除组数并省略开关，或显式设 `optimize_put_stagger=false`。 |

回放尾页直推、抢占恢复读取和 DP 均衡继续单独控制。负载均衡由 API 进程读取原始配置。
组合开关不会自动选择请求级传输，也不会更改 P 的切分策略。

**分层传输**可沿用两项组合开关。P、D 均设 `request_level_transfer=false`、
`npu_hbm_push=true`、`cross_layer_pull=true`。从上述 D 示例删除 `cpu_pull_prepare_depth`、
`cpu_pull_reserve_batch_layers`、`cpu_pull_publish_batch_layers`。此时 D 保留准备和发布优化，
不自动打开请求级专用的 Lane、事件省略和延迟发布。P 端按下文“短请求主 KV 直推 D 的驻留页”
中的分层示例设置，移除请求级专用选项。切换协议时先排空请求，再依次重启 D、P。

**核对生效值**时，检查本次启动日志。以下命令使用 D 节点仓库根目录中最近一次启动的日志。

```bash
log=$(ls -t pd-logs/d/*/server.log | head -1)
grep -E 'KVAF PD (Push control enabled|Push Plan enabled|optimize_decode_metadata=True)' "$log" | head -24
```

固定槽应显示 `fixed_slots=True`、`optimize_decode_metadata_delta=False`。
混合模式应显示 `fixed_slots=False`、`optimize_decode_metadata_delta=True`。
两种模式都需核对 `request_level_transfer` 与 P 的实际值。回退时恢复原来的完整配置，
仅移除组合键并保留依赖它们的参数可能触发原有的校验。

### Proxy 重试和 D 端取消

普通请求在 D 返回首个响应体数据块之前遇到 HTTP 传输或状态错误，Proxy 可以用新的
`X-Request-Id` 重新提交。D 会为新请求分配独立的 `kvaf_generation`。默认
`--max-retries 3` 包含第一次提交。首块之后断流会向客户端报告中断，Proxy 不会重放
已输出的内容。引擎显式要求 `recomputed` 时仍按原有逻辑续算，使用新的请求 ID。
同步 Decode 的同一批次位置只提交一次。

同一子请求、同一代且目的信息一致的回调共用一次 Prefill 派发。分配信息冲突返回
HTTP 409，已关闭的请求返回 HTTP 404。KVAF 模式下，Proxy 只在连接或连接池获取失败、
可确定尚未发送时自动重试 P。写入或读回包失败时，保留该次派发的失败结果，防止重复写 KV。

按需在 `scripts/kvaf_pd_performance_proxy.py` 或 `scripts/kvaf_pd_proxy.sh` 的启动参数中
增加 `--first-response-timeout 600`。单位为秒，默认 `0` 关闭。该值限制单次 D 提交至首块
的时间，包含排队，也用作 P 侧 HTTP 各阶段的 I/O 超时。请留出冷启动和长输入的排队时间。
首块超时会终止当前请求，不自动重试。后续 token 间隔不受该参数限制。

D 的 `kv_connector_extra_config.timeout` 独立控制接收告警和取消后的宽限期。D 等待超过
该时长会输出一次 `KVAF PD receive pending`，可用 `external`、`generation` 和
`endpoint` 关联 Proxy 日志。若调度器确认请求结束，D 从该时刻重新计时。宽限期结束后，
只有从未接受 Plan、没有传输任务和生产者接管记录的请求才会释放，日志显示 `action=release`。
仍在等待或可能有在途读写的请求保留原来的完成与取消流程，日志显示 `action=retain`。

### D 首 token 主 KV 稀疏读取

在 D 的 `--kv-transfer-config` → `kv_connector_extra_config` 设置
`"first_token_sparse_get": true`，默认关闭。D 收齐长请求的 KV 后，末 prompt token
的重算使用 LIDU 和 BatchGet，只回读有效 query 的 TopK 缺失项。整页对齐的 prompt
通过 ABC 续算最后一页。HBM 常驻的请求直接使用 HBM，短上下文和普通重算走原有 Prefill
路径。D 在首步计算前仍需确认 P 到 K 的完整历史 KV 已就绪。

使用 `batch_get` 时，LIDU 会校验每一行 TopK。D 只在首 token 回放时，将调度器
明确标记的 MTP 占位行临时指向本请求 ABC 中的末 prompt token。该 token 已驻留
HBM，占位行无需读取 DDR。框架在 SFA 和 LRU 反馈中屏蔽这些行，保留真实 query
的 TopK 和 LIDU 错误检查。此处理在 `optimize_decode_replay=false` 时同样生效。

单请求诊断可在 D 设置 `diagnostics_requests=1`、`verify_kv=false`，核对
`SFA_CALL` 中的 `phase="prefill_replay"` 和 `sparse_replay=true`。

### D 回放与 Decode 交接优化（默认关闭）

仅在 D 的 `--kv-transfer-config` → `kv_connector_extra_config` 中设置
`"optimize_decode_replay": true` 启用。省略或设为 `false` 时保留原有回放、SFA、
KV 加载及 Put 逻辑。该选项与 `first_token_sparse_get` 相互独立，P 和 K 无需配置。
对比测试时固定输入、并发和预热，只改变 D 的此项配置。

启用后，Push 和 Pull 继续共用接收完成检查。D 默认在 DP 协调前将包含回放的批次标为
eager。混合批按原顺序合并相邻 Decode 行的 SFA，保留每个请求的设备端实际长度。
回放所需的历史整页全部在 HBM 时，SFA 页表直接引用历史页和本轮暂存页，相邻的
此类回放也可合并执行。历史覆盖不完整时，普通回放继续逐请求从 DDR 读取历史。

在非混合架构的 GLM DSA 上，关闭 DSA CP 且同时启用 `first_token_sparse_get` 和
`optimize_decode_replay` 时，可在 D 的 `kv_connector_extra_config` 中额外设置
`"optimize_replay_graph": true`（默认关闭）。新请求完成远端 KV 接收后，若仅需回放
最后一个 prompt token，已有至少 2048 个历史 token，调度器已明确补齐草稿占位行，
且整批都满足 D 的固定验证宽度，D 将该批次交给原生图调度器选择执行模式。
例如 D 配置 MTP 3 时，每个请求需要 4 行。无需修改 P 的 MTP 宽度。
本地抢占恢复、历史不足 2048 个 token、未补齐或混有 Prefill 的批次保留原路径。

默认仅 Offload 请求可用上述首步优化。D 配置了正数 `kvaf_config.resident_threshold`
时，可在 D 的 `kv_connector_extra_config` 中增加 `"optimize_resident_replay_graph": true`。
它依赖 `optimize_replay_graph`。Resident 和 Offload 请求可以在同一批回放，也可以与
普通 Decode 合批。Resident 使用调度器预留的 HBM 页，预留范围须覆盖本轮所有查询行。
开启 `optimize_resident_direct_push` 时，D 核对 Push 完成后登记的 prompt 长度、目标页
和各层状态。未开启直接 Push 时，D 核对已提交的 DDR 整页与接收尾页，再按原流程
填充 HBM。Offload 仍按 TopK 稀疏读取，只有这类请求推进 ABC 和回放目录。
该图开关不改变 P、D 间的传输协议，也不会自行开启直接 Push。

对使用 `li_fetch` 的 D，已启用 `optimize_resident_replay_graph` 和
`optimize_resident_direct_push` 时，可单独设置 `"optimize_short_resident_replay": true`。
这允许首步已有 1 至 2047 个历史 token 的 Resident 请求参与原生选图。D 必须已绑定
LIFetchV2，并收到与当前请求长度、HBM 页和各层状态匹配的完整 Push。LIFetchV2
在可见历史不足 TopK 时使用有效条目，屏蔽多余位置。无历史、占位行不足、抢占恢复、
KV 未就绪均不放行。Offload 的 2048 门槛不变。首次验证应覆盖 127、128、129、
2047、2048 和 2049 token 的输入，分别核对单请求与混合批的输出。

BatchGet 在图捕获时为每组共享 TopK 的首层加入固定形状的选择操作。回放时屏蔽
占位行的 SFA 索引，在反馈前统一过滤 LRU 行。LIFetchV2 复用查询长度和有效掩码。
两种后端仍在执行前检查已提交的目录与尾页。开启 `decode_lock_log_interval` 后，
每个 Worker 按执行模式、回放决策和有无 Resident 回放去重记录 `KVAF_PD_REPLAY_GRAPH`。
`resident_replay=True` 表示该批含常驻请求的首步回放。
`decision=native_dispatch` 表示经过原生选图，`mode=FULL` 表示选中整图，
`decision=fallback` 表示保留原有的 eager 回放。统计退图比例需使用 Profiling。

启用 `first_token_sparse_get` 后，可在 D 的 `kv_connector_extra_config` 中设置
`"optimize_replay_directory": true`（默认关闭）。新请求首次稀疏回放时，若整行
目录比逐页更新记录更小，D 按请求批量上传各层的 DDR 地址和有效位。只复制已提交
的目录元数据。回放 token 所在的页仍留在 ABC，后续追加和旧映射清理沿用原路径。
短目录、已有发布记录和待清理映射的请求使用增量更新。Profiling 中可查看
`kvaf: cache_input_upload` 内的 `kvaf: replay_directory_upload`。

该选项复用输入环的完成事件，每个 Worker 额外预留两组锁页主机缓冲区，
占用约 `2 × max_num_seqs × Target 层数 × 每层目录页容量 × 9` 字节。
以 8 个请求槽、78 层和每层 1057 页计算，约为 11.3 MiB。图输入地址保持不变。

抢占后在 D 本地重算时，回放终点包含恢复时已有的输出 token。MTP 占位行不计入
可发布的 DDR 整页。没有新整页时，回放保留尾页并检查后台错误，不等待其他请求
的 Decode Put。多个请求有新整页时按层合并 Put。仅包含中间块的写入可复用后台
Put 线程，读取该请求历史、复用暂存区或释放对应请求前必须确认完成。最后一块有
新整页时同步发布。稳态 Decode 继续使用原有的 `put_interval_steps` 和
`put_overlap_steps`。

### D 侧连续 Decode 元数据复用（默认关闭）

在 D 的 `--kv-transfer-config` 中向 `kv_connector_extra_config` 加入
`"optimize_decode_metadata": true`。P 和 K 无需配置。支持 BatchGet 和 LIFetchV2，
可独立于首步图回放开启。启动日志中 `fixed_slots=True` 对应固定槽位，
`paged_reuse=True` 对应正数 `resident_threshold` 下的共享 HBM 页布局。

连续两步均为常规 Decode，Offload 行的已计算长度达到 TopK，且请求顺序、每行查询数、
补齐后的批量、槽位、HBM 绑定和各层状态都保持一致时，D 复用反馈行、查询边界、
预算和写入模板。Resident 和 Offload 可以同批。每步都用 MTP 修正后的设备位置，
分别解析 Resident 的 HBM 页和 Offload 的 ABC 环形槽位，更新各交错层的写地址。
DDR 新页提交、LRU 需要补种或各层进度变化时，执行原有的逐层映射检查。
首 token 回放、混入 Prefill、换序、dummy 和请求释放会使整批绑定失效。
回放后的首个常规 Decode 步重建正常查询掩码，后续稳定步才复用。

绑定有效时，反馈线程复用各行的 LRU 引用和查询边界快照，每步继续采集真实的命中、
缺失和错误信息。只有上一步每层已发布页数与快照一致，本步所有层的实际页数、
计算进度和写入终点也通过检查，才跳过空的目录更新。新页和回放仍走原有发布路径。

对照测试时只切换该选项，保持输入、并发、MTP 和 Put 窗口一致。比较相同批量下
`kvaf: cache_input_upload` 和 `kvaf: align_decode_writes` 的耗时及 H2D 次数，
再核对 TPOT、TTFT、输出吞吐和 MTP 接受率。

### D 侧变长请求优化（默认关闭）

以下字段仅写入 D 的 `kv_connector_extra_config`。保持现有 P 和 K 配置。
对已经使用正数 `kvaf_config.resident_threshold`、异步 Put 和 `verify_put=false`
的部署，可先只启用前两项验证元数据更新，再加入后两项验证跨 DP 错峰。

```json
{
  "optimize_decode_metadata": true,
  "optimize_decode_metadata_delta": true,
  "optimize_put_stagger": true,
  "put_stagger_groups": 1
}
```

| 选项 | 生效条件与作用 | 对照指标 |
| --- | --- | --- |
| `optimize_decode_metadata_delta` | 依赖 `optimize_decode_metadata` 和正数 `resident_threshold`。批次变化时逐请求检查槽位、HBM 绑定、接收状态和各层对象，复用仍有效的反馈行。常规页表和共享组页表各自只上传覆盖变化行的连续片段，缩批时清零尾行。位置、回放掩码及 ABC 边界按原流程更新。 | 新请求加入和退出时 `cache_input_upload` 的 P95、页表 H2D 字节数 |
| `optimize_put_stagger` | 按 DP 和稳定的请求槽位错开 Offload 整页回写，保持原 `put_interval_steps`、单个后台任务和 ABC 保护。后台繁忙时延后检查已确认的整页。同步 Put 沿用原流程。 | 回写窗口附近的 ITL P99、Put 次数、单次大小与等待 |
| `optimize_mtp_pipeline` | 依赖 `optimize_mtp_launch`。符合批量准备条件时先下发第一个 Draft，再在同一流准备后续步。首 token 回放还需要 `optimize_mtp_replay_launch`。若 RoPE 需要读取设备上的长度且没有 CPU 副本，沿用原顺序。 | Target 结束到首个 MTP Dispatch 的间隔、完整 Decode 步耗时及 MTP 接受率 |
| `optimize_decode_transfer_balance` | 仅支持单 API 进程、本地内部 DP 大于 1、`mp`、非弹性部署。仅在原生最低负载同分时，按未完成请求的预计长度和未输出首 token 的 prompt 长度选卡。长请求优先比较预计卸载量。显式路由和统计不完整时保留原生选择。 | 各 DP 待接收 token 数、TTFT P99 和输出吞吐 |

`put_stagger_groups` 默认 4，取值为 1 到 `kvaf_config.put_interval_steps` 的整数。
设为 1 只错开不同 DP。例如 DP8、周期 32 时，各 Rank 的提交窗口相隔 4 步。
设为 2 或 4 会继续拆分单个 Rank 上的请求，可能增加 SDK 调用次数。一个请求的层仍一起处理。
稳态纯 Decode 可独立使用已有的 `optimize_pd_decode_pipeline` 重叠 DP 通信和输入准备。

各轮固定输入顺序、预热、并发和采样参数，只切换一项并重启 D。短序列首步选图与
MTP 下发应单独验证输出一致性。若 TTFT、TPOT 或吞吐退化，关闭当轮选项并重启 D。
关闭基础能力前需同时关闭依赖它的选项。

### D 侧 MTP 跨步输入准备（默认关闭）

在 D 已启用 `--async-scheduling` 时，可在 `--kv-transfer-config` 的
`kv_connector_extra_config` 中加入 `"optimize_mtp_step": true`。P 和 K 无需配置。
该选项同时适用于 Push 和 Pull，独立于 `optimize_decode_replay`。

以 MTP3 为例，每行包含上一轮采样选出的 1 个 token 和 3 个草稿 token。
请求的行号保持不变、每行都调度了这 4 个 token 时，D 直接在设备上拼装下一步输入。
请求换位、新请求加入或草稿被截短时，仍由原生逻辑拼装。校验时单独检查每行的
草稿数和累计边界，等宽批次可复用 5 组只读索引。每步从本轮输入读取草稿 token，
保留原生拒绝采样、长度修正、图同步及 KV 读写顺序。

可临时设置 `diagnostics_requests=1`，检查 D 的 `server.log`。每个 Worker 首次
命中输入拼装和索引复用时，分别记录 `MTP_STEP_INPUTS` 和 `MTP_STEP_METADATA`。
性能对照时关闭诊断，固定模型、输入、预热和实际 Decode 批大小，只切换
`optimize_mtp_step`。比较上一步 MTP 结束至下一步 Target 下发的间隔、各 rank
首个 Dispatch 到达时间差、TPOT P95/P99、MTP 接受率和全局 TPS。

### D 侧 MTP 多轮输入合并准备（默认关闭）

仅在 D 的 `--kv-transfer-config` → `kv_connector_extra_config` 中设置
`"optimize_mtp_launch": true`。适用于 GLM DSA、异步调度、保留 padding 的原生
eager MTP，要求关闭 DSA CP。该项独立于 `optimize_mtp_step` 和接收线程优先级。

以 MTP3 为例，第 1 轮保留原有输入和注意力元数据。完成拒绝采样的长度修正后，
一次准备第 2、3 轮的位置、长度和槽位，逐个位置查物理页，分别保留各轮的槽位缓冲区。
前向复用这些位置和 LM Head 的补齐索引。草稿仍按顺序计算，采样和跨卡通信顺序不变。
混有实际 Prefill、草稿数缩短或输入宽度不一致时沿用原路径。首 token 稀疏回放默认也沿用原路径。

用 `diagnostics_requests=1` 检查 D 端首次命中的 `MTP_BATCHED_LAUNCH`。
正式压测关闭诊断。先固定接收配置，再单独切换此项，对比 MTP 首层和后两轮
Dispatch 的到达时间差、草稿接受率、TPOT 和全局 TPS。

### D 侧首 token 回放与 MTP 下发（默认关闭）

只在 D 的 `kv_connector_extra_config` 中合并以下配置。保留已有字段时避免重复键。
P、K 的配置、算子和 SDK 均无需修改。

```json
{
  "first_token_sparse_get": true,
  "optimize_decode_replay": true,
  "optimize_replay_graph": true,
  "optimize_mtp_launch": true,
  "optimize_mtp_replay_launch": true,
  "optimize_mtp_continuity": true,
  "optimize_decode_buffers": true,
  "decode_lock_log_interval": 64
}
```

- `optimize_mtp_replay_launch` 依赖 `optimize_mtp_launch` 和 `optimize_replay_graph`。
  首步回放可以和稳态 Decode 同批。只有本轮 Target 通过 FULL 图回放检查、实际请求顺序
  和批次代次一致、每行验证宽度完整，才用拒绝采样修正后的位置和长度批量准备后续草稿。
  第一次草稿前向仍走原生 eager 路径。抢占恢复、缺少占位或行序不符时保留逐轮准备。
- `optimize_mtp_continuity` 可单独开启。对来自固定连续表的 BatchGet 缺失计数或
  LIFetchV2 错误码，在原反馈流上一次异步回传整个小表。后台线程等复制完成后只读取
  有效列和共享组的首层。大块 TopK 槽位数据仍按原来选中的层和有效查询回传。
  开启 `optimize_decode_replay` 时，已全部发布到 DDR 的首步回放完整页可直接作为
  Decode Put 的初始进度。任何一行有新确认的完整页时仍记录生产事件，Put 窗口保持不变。
- `optimize_decode_buffers` 可单独开启。D 初始化时创建反馈流、预热事件并预分配当前
  反馈环的锁页内存。每个 Worker 的槽位预分配量为反馈层数 × 最大请求数 ×
  (1 + 草稿数) × TopK × 4 字节 × 环深，上限 64 MiB，小表另计。
  超出预分配容量时按原逻辑扩容。该项不会合并计算流和反馈流。

开启 `optimize_mtp_launch`、以上三项中至少一项且 `decode_lock_log_interval` 大于 0 时，
每个 Worker 按该间隔输出 `KVAF_PD_MTP_LAUNCH`。计数单位为采样批次。
`replay` 是含稀疏回放的批次，`batched` 是其中命中批量准备的批次。
`fallback_target`、`fallback_rows`、`fallback_shape` 分别表示缺少本轮有效的图回放记录、
请求顺序或数量不一致、草稿形状等条件不符。`disabled` 表示回放优化未开，
`not_called` 表示原生流程未调用批量准备入口。

各时延为 Host 耗时，单位为微秒。`target_to_mtp` 从 Target 执行结束计到第一次草稿
前向调用前，包含两次计算之间的调度和入锁等待。`sample_to_propose` 从采样取得锁计到
进入提议函数。`replay_prepare` 和 `prepare` 分别统计含回放和普通批次从提议入口到
第一次草稿前向前的耗时。结合 `KVAF_PD_DECODE_LOCK` 和设备时间线检查各 Rank 差异。
对照时固定输入、并发、预热和其余开关，逐项开启，比较 TPOT、TTFT、接受率和输出一致性。
关闭三个开关即可恢复原路径。

### D 侧计算优先与入口耗时（默认关闭）

以下字段只放在 D 的 `--kv-transfer-config` → `kv_connector_extra_config`。
保留当前 P、D 已开启的 `npu_hbm_push` 和 `cross_layer_pull`。P 和 K 无需修改或重新编译。

```json
{
  "decode_compute_priority": true,
  "decode_lock_log_interval": 64
}
```

- `decode_compute_priority` 默认 `false`，仅支持跨层 Push。计算与接收同时排队时，
  优先让 Target 或采样进入 Runtime。接收已排队时，最多连续准入两次计算，再放行一次接收。
  已在执行的临界区继续完成，两次计算调用之间不保留锁。原有 `decode_priority_pull`
  仍控制 NPU READ，二者互不替代。
- 启用计算优先后，D 在 Runtime 锁内检查请求归属，从与 Decode Put 共用的空闲池
  独占本批 DDR 槽位，记录此时的计算序号。槽位尚未发布，后续 Decode 无法读取，
  其他 Put 也无法分配它们。接收线程在锁外等覆盖该序号的 `compute_done`。
  等待期间计算线程用备用 Event 记录新工作，完成确认只覆盖实际等到的序号。
  后续预留需要更新的序号时仍须等待。
- 接收线程重新持锁检查请求、代次、取消状态及目录归属，默认在锁内调用 SDK Prepare。
  逐层通道在锁外校验传输描述符并执行原有 DMA、Wait 和 Commit，发布目录仍持锁。
  等待失败或请求取消时，先确认 Ready 已取消才回收未交给 SDK 的槽位。
  Prepare 结果不明或 DMA 仍未确认时保留资源，禁止提前复用。HBM Push 的目标页
  授权、预取 Stream 汇合、完整请求发布条件和原有 Decode Put 复用检查保持不变。
- `decode_lock_log_interval` 为非负整数，默认 `0`。可独立打开以采集基线。每个 Worker
  按 `target`（execute_model）和 `sample_mtp`（sample_tokens，含采样和草稿）分别计数，
  每满指定次数在 D 的 `server.log` 输出一条 `KVAF_PD_DECODE_LOCK`。只使用主机时钟。
  计数包括相应入口的空调用，不能直接对应设备 Step 或单轮 MTP。

| 字段 | 解读 |
| --- | --- |
| `gap_avg_us`、`gap_max_us` | 上一次相邻的另一阶段退出到本次尝试入锁的主机间隔，包含调度和空闲。仅统计两阶段交替的样本，见 `gaps`。 |
| `wait_avg_us`、`wait_max_us` | 计算发起准入到获取 Runtime 锁，包含优先级排队和线程调度时间。 |
| `queue_avg_us`、`runtime_avg_us` | 优先级排队和获准后取锁的平均时间。关闭优先级时全部计入后者。 |
| `peak_queue_us`、`peak_runtime_us`、`peak_fence_us` | 最长一次入锁等待的排队、取锁时间，及其中与接收线程持锁等计算事件重叠的时间。第三项已包含在前两项内。 |
| `hold_avg_us`、`hold_max_us` | 计算持锁时间，包含主机下发和调用内等待。 |
| `peak_wait_start_ns`、`rx_overlap_us` | 本窗口最大入锁等待的主机 Unix 起始时间，以及这次等待与已观测接收临界区的累计重叠时长。 |
| `longest_rx`、`longest_rx_us` | 这次等待中重叠最长的单次接收阶段和重叠时长。只覆盖所标注的接收区间，`none` 不能排除其他等待。 |
| `cpu_fence_outside_total`、`cpu_fence_reuse_total`、`cpu_fence_advanced_total` | 开启计算优先后，累计锁外等待、直接复用已确认记录、锁外等待期间计算序号前进的次数。原来的 `cpu_fence_fallback_total` 已移除。 |

每满一轮 Target 统计窗口，若有接收活动，另输出一条 `KVAF_PD_RX_LOCK`。
各项的 `_calls`、`_avg_us`、`_max_us` 为该窗口内完成的调用次数、平均和最大耗时。

| 阶段 | 统计范围 |
| --- | --- |
| `plan`、`cpu_pull`、`validate`、`pull_done` | 地址计划、CPU Pull 接单、Ready 校验和批次结束的 Runtime 持锁时间。 |
| `cpu_prepare`、`cpu_publish` | CPU 预留及 Prepare 的分段持锁时间，和 Commit 后写入 DDR 目录的持锁时间。每批可以多次入锁。锁外 Prepare 不计入持锁时间。 |
| `complete`、`publish` | 走 Runtime 的完成处理及其内部的整请求发布。只走完成状态锁的快速确认不计入。 |
| `cpu_reserve`、`cpu_sdk_prepare` | `cpu_prepare` 内的空闲槽位分配和 SDK Prepare 子阶段。 |
| `cpu_sdk_prepare_outside` | 在 Runtime 锁外执行 SDK Prepare 的耗时。独立请求跟踪中的 `D.cpu_prepare` 记录两种路径的 SDK 调用。 |
| `fence_locked`、`fence_outside` | 接收时锁内和锁外等待计算事件的耗时。锁外等待不占 Runtime。 |

子阶段与外层持锁时间有重叠，请勿相加。窗口内未发生的阶段不输出。
日志不包含 HBM 目标页的 `push_fence` 等待。若入口等待很短但 MTP 下发仍晚，
继续检查持锁区内的主机工作和设备依赖。

对照时同一批请求、相同预热和并发下先用 `false` 与 `64`，再只切换计算优先为 `true`。
对齐八卡同一轮的首个 Target、首个 MTP Dispatch 与等待峰值，分开检查纯 Decode、
接收活跃及发生回放的批次。记录 TPOT、TTFT、全局 TPS 和 MTP 接受率。
正式计时将日志间隔设为 `0`。删除这两个字段恢复默认行为。每次切换前排空请求，
按 D、P 顺序重启实例，让 P 重新注册到新 D Worker，避免沿用旧的目标地址与会话。

### 减少 Push 控制消息和 D 侧主机开销

更新 P、D 两端的框架 Python 代码。仅在 D 的 `--kv-transfer-config` →
`kv_connector_extra_config` 中合入以下字段，保留其他设置。开关默认关闭，
要求 P、D 已启用 `npu_hbm_push` 和 `cross_layer_pull`。已能运行 Push 的环境无需重编 SDK 或修改 K。

```json
{
  "optimize_push_control": true
}
```

排空请求后先重启 D，再启动 P 重新注册。D 的 `server.log` 应出现
`KVAF PD Push control enabled`。P 的 `KVAF PD source initialized` 中
`target_ack_batch_peers` 为协商成功的 D 端点数量。八个 D 端点都启用时，每个参与传输的
P Worker 应显示 `target_ack_batch_peers=8`。未协商成功的端点继续逐层清理。

- 每层仍由 `complete` 或恢复查询 `status` 确认完成。P 仅将同一发送 Worker、
  同一请求、同一 chunk 已确认的 Target 任务合并发送 `ack_complete`，每批最多 32 个，
  最后一层完成时发出余数。MTP 沿用独立异步清理队列。无需等待清理批次凑满才允许源块复用。
- D 为每条控制连接的处理线程绑定一次设备，复用注册期间的固定层布局。每次仍按请求计算块表、
  尾页和传输地址。CPU Pull 运行时仅在并发恢复查询需要等待时创建主机事件。
  没有传输数据的 TP 成员仍逐层确认，最后一次贡献仍在 Runtime 锁内发布。
- 对照测试固定 `decode_compute_priority` 和 `decode_lock_log_interval`，只切换
  `optimize_push_control`。分别观察接收活跃与纯 Decode 时八卡首个 Target、首个 MTP
  Dispatch 的到达时间差，同时比较 TPOT、TTFT、全局 TPS 和 MTP 接受率。正式计时关闭诊断日志。

### D 侧 Push Plan 与 Decode Runtime 解耦

仅在 D 的 `--kv-transfer-config` → `kv_connector_extra_config` 中合入以下字段。
默认关闭。P、D 需已开启 `npu_hbm_push` 和 `cross_layer_pull`。
保留原有的 `decode_compute_priority`、`optimize_push_control`、MTP 和 KV 配置。

```json
{
  "optimize_push_receive": true
}
```

普通 Plan 在主机上根据本轮调度块表、已预留的尾页槽位和注册布局计算传输地址。
计算前后用短时元数据锁检查请求代次、来源及该层 TP 成员的传输进度。
在计算期间取消或更换的请求无法提交旧计划。普通中间 chunk 在 CPU Pull 成功发布时
解除对已提交传输的引用，保留重试需要的批次和计划信息，下一次 Plan 无需为此重新获取
Runtime 锁。仍持有 SDK 句柄的异常任务继续受 Runtime 保护。
被 `diagnostics_requests` 选中的请求沿用原 Plan 路径。
目标页写入授权、CPU Pull、完成确认以及 Decode 可见性条件保持不变。

排空流量后先重启 D，再启动 P 重新注册。D 启动日志应出现
`KVAF PD Push Plan enabled outside Decode Runtime`。无需修改 K 或重编 SDK。
删除该字段或设为 `false` 可回退。对照时固定并发、输入输出长度和预热方式，
将单 chunk 与多 chunk 样本分开，先检查 TPOT、全局 TPS 和 MTP 接受率，再比较
TTFT、`D.control.plan` 及其中的 `D.runtime_lock_wait`。普通 Plan 不再进入 Runtime
时没有对应的锁等待事件。单独核对 CPU Pull 的等待，避免把不同阶段的重叠时间相加。

### CPU Pull 等待与多 chunk 传输

以下字段分别合入对应节点的 `--kv-transfer-config` → `kv_connector_extra_config`。
两端都要开启 `npu_hbm_push` 和 `cross_layer_pull`。保留原来的 Decode 优先级、
卸载、预取和 MTP 配置。无需重编 SDK 或更换 K 服务。

**D 侧**

```json
{
  "optimize_push_receive": true,
  "optimize_cpu_pull": true
}
```

`optimize_cpu_pull` 默认关闭，依赖 `optimize_push_receive`。普通 CPU Pull 使用
元数据锁认领任务、校验 Ready 并通知完成。若已开启 `decode_compute_priority`，
DDR 预留时能立即取得事件等待权的线程会在同一次进入 Runtime 时固定计算事件，
随后在锁外等待。竞争时仍在 Runtime 锁外排队。
DDR 预留和发布、计算依赖、DMA 完成确认以及最终可见性检查继续生效。
详细采集中的 `D.cpu_lane_wait` 和 `D.cpu_publish_wait` 分别记录等待接收通道和
进入发布临界区的时间。默认都包含在 Pull 耗时内。启用下文的请求级延迟发布后，
尾批的发布等待发生在 `complete_transfer` 期间。

若已启用 `optimize_cpu_pull` 和 `decode_compute_priority`，可在 D 额外设置
`"optimize_cpu_pull_prepare": true`（默认关闭）。接收线程独占未发布的 DDR 槽位，
确认之前的计算事件并复核请求归属后，释放 Runtime 锁和事件等待权，再调用
SDK 的并行 Prepare。等待期间 Target 和 Sample/MTP 可以进入计算。接收通道仍持有
原任务，提交前再次检查归属，Commit 之后才允许发布。取消时须确认 Abort 和 Ready
取消后才能回收槽位。诊断请求仍走原有的持锁路径。

在此基础上可单独开启 D 的 `"optimize_cpu_pull_publish": true`，默认关闭，
依赖 `optimize_cpu_pull_prepare=true`。每批整页只展开一次 SDK 的 Put 条目，
逐项校验 key、长度、地址、覆盖范围和非重叠性。Commit 成功后，接收通道继续持有
该批槽位，在 Decode Runtime 锁外读取并校验 SDK 返回的 DDR 地址目录。持锁确认
Runtime、组和请求目录状态后再发布。诊断请求与普通 Pull 保持原流程。
用相同输入和并发对比 `KVAF_PD_RX_LOCK` 的 `cpu_publish` 持锁时间、
Target 和 Sample/MTP 的等待峰值，以及客户端 TPOT 均值和 P99。

若已启用 `optimize_push_receive` 和 `final_contribution_fast_path`，可在 D 的
`kv_connector_extra_config` 中设置 `"optimize_push_retire": true`（默认关闭）。
默认在最后一个 chunk 的 CPU Pull 完成 Commit 和目录发布后逐批解除对 Put 的引用。
启用请求级延迟发布时，目录校验成功并进入待发布队列后即可解除引用。
每层快速完成后可清理已无传输句柄的计划，保留重试所需的状态和 ACK 身份。
最后一个贡献者仍在 Runtime 锁内校验并发布整份请求。诊断和未决事务保留原路径。
可对比 `KVAF_PD_RX_LOCK` 的 `complete_max_us` 及计算入口等待与 `complete` 的重叠时间。

建议保持压测输入、并发、预热和采集方式一致，先单独验证锁外 Prepare，再叠加
`optimize_replay_graph`。对比 `KVAF_PD_DECODE_LOCK` 的两类计算入锁等待、
各 DP 的 Target 退图轮数和输出一致性，同时记录 TPOT、TTFT、TPS 和 MTP 接受率。

**P 侧**

```json
{
  "optimize_push_dispatch": true,
  "push_chunk_min_tokens": 8192
}
```

两个选项可独立启用，均要求原生 GLM Prefill 的物理块写入跟踪。

- `optimize_push_dispatch` 默认关闭。按注册源组和 D 端点保序发送，独立端点
  轮转使用每个源组最多 4 个工作线程。一个端点的慢请求不会占用其他端点的源。
  Target 和 MTP 仍检查物理块冲突，不能证明安全时等待。调度排队计入
  `P.executor_wait`，同端点的顺序由队列保证，无需在线程内等待上一 chunk。
- `push_chunk_min_tokens` 默认 0，保持逐 chunk 发送。正值须为 128 的倍数。
  首次有完整页即发送，中间按每个请求新增的完整页累计到阈值再发，末次无条件发送剩余
  KV 和尾页。抢占恢复时使用当前物理块表。此参数不改变计算的 token 预算。
  8192 可用于每步 4096 token 的长请求对照。单 chunk 请求不会减少 Plan 数量。
  阈值过大会推迟传输，减少计算和通信的重叠。

建议先只开 D 侧 CPU Pull 优化，再打开 P 侧调度，最后将合并阈值从 0 调到 8192。
排空后依次启动 D 和 P，检查 D 的 `KVAF PD Push Plan enabled` 和 P 的
`KVAF PD source initialized` 日志。对照时固定预热、输入和并发，按单 chunk 和
多 chunk 分组比较 Plan 数、源块复用等待、CPU Pull 耗时及 TTFT，同时检查
TPOT、全局 TPS 和 MTP 接受率。删除新增字段即可恢复原来的调度和 CPU Pull 路径。

### P 侧本地 DDR 前缀缓存（可选，默认关闭）

P 上的 vLLM 先查本卡 HBM 前缀缓存，再由 LMCache-Ascend 尝试从本机 DDR 补齐连续前缀。
只有剩余部分进入 Prefill 计算。TP1 时各 DP 独立保存。单机 DP1、TP8 时，
TP0 从本机 DDR 读取命中的完整块，在 TP 组内广播。每张卡按自己的槽位映射回填主 KV、
Indexer、Scale 和 MTP 缓存。各卡保留完整 HBM 副本，只有 TP0 保存本地 DDR 副本。
该功能不提供跨 DP 共享，也不改变 KVAF 向 D 和 K 传输时的多源分工。
D-first 路由、P–D 建链和 P–K 注册沿用 KVAF。仅增加本功能时，D 和 K 无需重新编译或修改配置。

#### LMCache 安装与启用

当前适配范围为 GLM DSA、PP1、eager MTP1、FP8 主 KV 与 Indexer。
TP 共享要求单机 DP1、Target 与 MTP 的 TP 数一致、各卡持有完整的 MLA KV，
且 TP Rank 与逻辑 NPU 编号一一对应。P 不启用上下文并行。
保留 P 端的 `--enable-prefix-caching`、`--block-size 128`、`enable_dsa_cp=false` 和
`c8_enable_reshape_optim=false`。在能访问 NPU 的 P 容器内，确认 hcomm 头文件与 CANN 兼容，
从框架根目录执行以下命令。

```bash
export KVAF_PD_PYTHON=/usr/local/python3.12.13/bin/python3
bash scripts/build_kvaf_pd.sh p --with-lmcache
```

构建脚本从 GitHub 检出 `TX-POC/LMCache` 的 `v0.4.5`（`a7934b79`）和
`TX-POC/LMCache-Ascend` 的 `dsv4_support_045`（`bbcdf0e2`），按子模块配置从 GitCode
拉取 hcomm 和 kvcache-ops。看到 `LMCACHE_P_BUILD_OK` 和 `A_BUILD_OK` 后，核对
`scripts/p_start.sh` 加载的是本次生成的 `env-p.sh`。已经构建好上述固定版本的环境，
切换下表中的部署方式时只需更新框架与配置并重启 P。

在 [p_start.sh](../scripts/p_start.sh) 中将 `enable_prefill_lmcache=false` 改为
`enable_prefill_lmcache=true`，并按下表设置 `tp_size`。脚本自动计算本地 DP 数并选择 YAML。

| P 侧部署 | 脚本设置 | 本地 DDR 模板 | 主机缓存预算 | `optimize_prefill_transfer_balance` |
| --- | --- | --- | --- | --- |
| TP1 / DP8（默认拓扑） | `tp_size=1` | [lmcache_p.yaml](../scripts/lmcache_p.yaml) | 8 × 32 GiB | `true` |
| TP8 / DP1 | `tp_size=8` | [lmcache_p_tp.yaml](../scripts/lmcache_p_tp.yaml) | 1 × 256 GiB | `false` |

如果 shell 中保留了旧的 `LMCACHE_CONFIG_FILE`，它会覆盖脚本自动选择的路径。
使用模板时先清除旧值。按第 4 节顺序在 D 就绪后启动 P。

```bash
unset LMCACHE_CONFIG_FILE
bash scripts/p_start.sh
```

**自维护脚本**　在启动 vLLM 前将 `LMCACHE_CONFIG_FILE` 指向对应 YAML 的绝对路径。
在 P 的 `kv_connector_extra_config` 中加入 `"enable_prefill_lmcache": true`，
保留 `PDKVoffloadConnector` 和 `kv_producer`。TP8 模式设置
`--tensor-parallel-size 8 --data-parallel-size 1 --data-parallel-size-local 1 --pipeline-parallel-size 1`，
关闭 `optimize_prefill_transfer_balance`。保留 P、D 的 `source_tp0_only=false`，
本地 DDR 只存一份与 PD 只用 TP0 发送是两个独立选项。
GLM-5.3 在 TP8 下每卡有 8 个查询头，当前 Hybrid SFA 算子固定按 64 个头访问。
P 模板在 TP8 下自动使用原生 QSFA，自维护脚本同步设置
`VLLM_ASCEND_ENABLE_GLM53_HYBRID=0` 和 `VLLM_ASCEND_GLM53_ALLOW_MTP=0`。

关闭时将 `enable_prefill_lmcache` 改回 `false` 并重启 P。重启后本地 DDR 缓存清空。

#### LMCache 参数与容量

以下参数写在对应拓扑的 P 侧 YAML。
建议首次测试只调整 `max_local_cpu_size`，其余值受当前适配约束。KVAF 的分层或请求级发送仍由原有配置控制。

| YAML 参数 | 模板值 | 作用与约束 |
| --- | --- | --- |
| `local_cpu` | `true` | 启用 P 本机 DDR 缓存，保留 vLLM 原生 HBM 前缀缓存 |
| `max_local_cpu_size` | TP1 为 `32`，TP8 为 `256` | 单个 DDR 池容量上限，单位 GiB，必须大于 0 |
| `chunk_size` | `128` | 每 128 个 Token 为一个缓存块，与 vLLM 的 `--block-size` 一致 |
| `pre_caching_hash_algorithm` | `sha256` | 用 SHA-256 计算前缀缓存键，与当前 vLLM 哈希配置对齐 |
| `save_unfull_chunk` | `false` | 只保存完整块，尾部不足一块的行不写入 DDR 前缀缓存 |
| `enable_blending` | `false` | 只复用连续前缀，不拼接非连续的历史片段 |
| `use_layerwise` | `false` | 按块批量读写所有层的 KV，关闭 LMCache 逐层加载与保存 |
| `enable_async_loading` | `false` | DDR → HBM 同步回填完成后再计算剩余 Token |
| `store_async` | `false` | HBM → DDR 同步保存可复用的新增 KV |
| `enable_pd` | `false` | 关闭 LMCache 自带的 PD 传输，KVAF 继续负责 NPU Push 和 CPU Pull |
| `enable_p2p` | `false` | 关闭 LMCache 实例间的点对点缓存共享 |
| `extra_config.save_only_first_rank` | TP1 为 `false`，TP8 为 `true` | 显式选择各卡独立保存或仅 TP0 保存。与拓扑不符时启动失败 |
| `lookup_server_worker_ids` | TP8 为 `[0]` | 只由 TP0 服务查找，避免其他 Rank 重复建池 |
| `extra_config.broadcast_shard_size` | TP8 为 `4` | 每次最多广播 4 个完整块，LMCache-Ascend 可根据可用 HBM 下调 |

**P 主机缓存预算 = 本机 DDR 池数 × `max_local_cpu_size`**。TP1 / DP8 单机有 8 个池。
每个 worker 配置 16、32、64 GiB 时，缓存预算分别为 128、256、512 GiB。
TP8 / DP1 只有一个池。每卡另需为广播双缓冲预留约
`2 × 实际分片块数 × 每块所有层的 KV 字节数` 的 HBM。
还需为操作系统、框架和临时缓冲预留内存。P 本机预算与 D 在 K 节点申请的 DDR 容量分别核算。

#### 如何确认 DDR 前缀命中

MTP 第 i 行依赖下一枚 Token。缓存键包含首 Token 和请求的缓存隔离标识，
前 128 行还要匹配第 129 个 Token。长度为 N 的非空提示词最多可复用
`floor((N - 1) / 128) × 128` 行，最后一行保留给计算。
抢占恢复、接近长度上限而跳过草稿、多模态和 LoRA 请求绕过这层 DDR 缓存。
同步回填前会等待相冲突的 KVAF 源页读取完成。已分配的回填若不完整，P 会在发送前报错。

在同一 P rank 先发冷请求，再用其他前缀挤出 HBM 中的目标块，保留 DDR 中的副本。
随后重复原请求，再测试第 129 个 Token 分叉的请求。与关闭开关时的确定性输出比较。
在框架根目录查看最新一轮 P 日志。

```bash
log=$(ls -t pd-logs/p/*/server.log | head -1)
grep -E 'KVAF P local LMCache enabled|Initialize storage manager on rank|Ascend broadcast stream initialized' "$log"
grep -E 'LMCache hit tokens|Retrieved [0-9]+ out of|Stored [0-9]+ out of' "$log" | tail -60
```

启动时核对 `KVAF P local LMCache enabled` 和各 worker 的设备号。TP8 预期仅 Rank 0
初始化 Storage Manager，8 张卡都初始化广播流。运行时按同一请求 ID 对照日志。
例如 512 Token 的请求在 HBM 已命中 128 行，`LMCache hit tokens: 384` **包含**这 128 行。
`need to load: 256` 是计划回填量，`Retrieved 256 out of 256 required tokens` 确认实际恢复了 256 行。
P 只需计算剩余的 128 行，新 D 请求仍需收到完整的 512 行 KV。`Stored` 表示本次保存量。
HBM 命中率已经较高时，额外查找和同步保存可能增加耗时。建议同时比较 TTFT、TPOT、P 实际计算 Token 数和主机内存占用。

#### Ascend 950DT 构建时找不到平台文件

如果 CANN 9.2.0 报 `Ascend950dt_9582.ini` 缺失，在 P 的服务容器内检查设备和平台配置。

```bash
npu-smi info -t board -i 0 -c 0 | grep -E 'Chip Name|NPU Name'
cann=${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0}}
find -L "$cann/$(uname -m)-linux/data/platform_config" -maxdepth 1 -iname 'Ascend950dt_9582.ini' -print
```

固定版本的 LMCache-Ascend 优先拼接 `npu-smi` 返回的芯片名和 NPU 名。能读取设备信息时，
只设置 `SOC_VERSION` 无法覆盖检测结果。若 CANN 提供 `Ascend950DT_9582.ini`，
更新后的 P 构建入口会在独立构建副本中使用实际大小写，重新执行带 `--with-lmcache` 的命令即可。
若没有同名文件或有多个大小写候选且无精确匹配，请核对 CANN 路径和对应硬件的开发包。
不要用 `9582x` 或其他型号的配置替代 `9582`，无需修改系统目录或创建软链接。

#### CANN 9.2 编译 PAC 时提示掩码类型不支持

在 Ascend 950DT 上，如果日志指向 `kernels/pac_coder/dec.cpp` 的 `CompareScalar` 和
`Select`，并出现 `SupportType<signed char, unsigned char>()`，请检查编译脚本版本。
固定的 `kvcache-ops`（`c3db0eb7`）用 `int8_t` 存放比较掩码，两个算子共用的掩码需要 `uint8_t`。
即使只启用本地 DDR 前缀缓存，构建 `c_ops.so` 时也会编译 PAC。

在 P 容器重新执行 `bash scripts/build_kvaf_pd.sh p --with-lmcache`。
出现 `LMCache-Ascend PAC mask: uint8_t` 表示[掩码补丁](../scripts/patches/kvcache-ops-pac-mask.patch)
已应用到临时副本。仍需确认 `LMCACHE_P_BUILD_OK` 和 `A_BUILD_OK`。保留原始子模块和 CANN 头文件，
无需更改 FP8 KV 配置或重新编译 D、K。

### P 侧按 token 和 Target 层合并发送

需要同时控制发送长度和层数时，在 P 的 `kv_connector_extra_config` 中把
`push_chunk_min_tokens` 从整数改为对象。下例只列出相关字段，保留原有端点和模型配置。

```json
{
  "npu_hbm_push": true,
  "cross_layer_pull": true,
  "optimize_push_dispatch": true,
  "optimize_push_pipeline": true,
  "optimize_push_scheduler": true,
  "optimize_push_completion": true,
  "optimize_push_window": true,
  "push_chunk_min_tokens": {"tokens": 16384, "layers": 4}
}
```

| P 侧配置值 | 发送时机 |
| --- | --- |
| `8192` | 沿用整数模式。先发首批完整页，之后按 8192 token 累计，最后补齐。 |
| `{"tokens": 16384, "layers": 1}` | 从第一批起累计 16384 token，逐层发送。 |
| `{"tokens": 16384, "layers": 4}` | 达到相同长度后，最多合并 4 个 Target 层的控制消息。 |
| `{"tokens": "full", "layers": 1}` | 只在该请求的最后一次 Prefill 调度中发送，逐层覆盖整个 prompt。 |
| `{"tokens": "full", "layers": 4}` | 只在最后一次调度中发送整个 prompt，最多 4 层一组。 |

- 对象必须同时提供两个字段。`tokens` 取 128 的正整数倍或 `"full"`。每个请求从 D
  尚未接收的第一页开始累计，包含 P 本地前缀命中的页。达到阈值时发送当前全部完整页，
  最后一次无条件发送剩余内容和尾页。抢占恢复后按最新物理块表重新取址。
  `--max-num-batched-tokens` 继续控制每步计算预算。单个冷请求每步计算 4096 token
  时，16384 通常对应 4 步。多请求共享计算预算时步数会变化。
- `layers` 取 1 到 8。大于 1 时需要开启上例中的调度链，`optimize_push_completion`
  和 `optimize_push_window` 可选。每组等待已纳入的层各自的写入事件，再合并 Plan，
  按物理源组分别合并 Complete。每个源组的在途上限默认 2 层，开启
  `optimize_push_window` 后为 4 层。达到窗口、尾组不足或即将复用源页时可提前发出。
  MTP 沿用相同长度边界，默认使用独立的事件和发送通道，不参加 Target 合组。
- 同一请求、同一传输区间、同一 TP 贡献者的 Target 层才能合组。每层仍有独立的
  job、地址、WRITE 结果和 CPU Pull Ready。合并减少控制交互，不减少必须传输的 KV
  字节，也不把多次 CPU Pull 合成一次 SDK 调用。完整请求模式可能推迟首批传输，
  建议先用 16384 和 4 层做对照。

排空后先更新重启 D，再更新重启 P，无需重编 KVAF SDK 或改 K。D 需启用
`npu_hbm_push`、`cross_layer_pull`、`optimize_push_receive`，设置
`diagnostics_requests=0` 和 `verify_kv=false`。建议保留 `optimize_push_control=true`
以合并清理 ACK。P 日志 `KVAF PD source initialized` 中的 `target_batch_peers`
表示支持合组的 D 端点数。旧端点、未启用该能力的端点、P 选中的诊断请求以及预估超过
控制帧上限的请求按层发送，保留长度阈值。

在相同预热和并发条件下，先对照相同 `tokens` 下的 1 层和 4 层。使用 detail 采集时，
按 `rpc_begin` 中的 `connector.plan_batch`、`connector.complete_batch` 统计实际 RPC，
`batch_size` 表示本次包含的层数。逐层完成记录用于核对完整性。同步检查输出、
TPOT、TTFT、全局 TPS 和 MTP 接受率。回退时只需在 P 上恢复原整数值并重启。

### P 侧等完整 Prefill 计算完成后再传输（默认关闭）

只在 P 的 `kv_connector_extra_config` 中配置。保留现有 D 端点和模型参数，
P 需要支持原生 GLM Prefill 源块跟踪。以下为相关字段。

```json
{
  "npu_hbm_push": true,
  "cross_layer_pull": true,
  "optimize_push_dispatch": true,
  "optimize_push_pipeline": true,
  "optimize_push_scheduler": true,
  "push_chunk_min_tokens": {"tokens": "full", "layers": 1},
  "push_after_prefill": true
}
```

`tokens="full"` 让调度器只提交本步完成整个 prompt 的请求。单独设置它时，
最后一个 chunk 仍可边算边传。开启 `push_after_prefill` 后，P Worker 在原生采样成功、
MTP 完成或明确跳过后，在模型流记录一次 Event。后台线程确认 Event 就绪后，本批
Target 和 MTP 才能发起 Plan、HBM WRITE 和 CPU Pull。每个发送 TP 独立确认本地
KV 就绪，无额外跨卡屏障。跳过的 MTP 只发送空贡献。

`layers` 继续控制 Target 元数据分组。各层保留自己的 MR、地址映射和完成确认。
MTP 复用本批 Event，仍走独立通道，无需额外开启 `npu_hbm_push_mtp_host_sync`。
同层多请求 WRITE、请求级 Plan 和传输窗口可独立配置。后续计算可以与后台传输重叠，
源页发生写冲突时仍须等待原传输完成。

首次对照保持 `optimize_push_request_plan=false`，只切换 `push_after_prefill`。
排空后重启 P，检查 `KVAF PD source initialized` 中的 `push_after_prefill=True`。
detail 采集为每个采样命中的发送批次记录一次 `P.production_wait`，并为每个
采样请求记录 `P_PREFILL_READY_OBSERVED`。离线报告将同一就绪时间关联到各层，
标记为 `observation=prefill_event`。这个时间表示后台线程确认整批 KV 就绪的时刻，
无法据此推算单层设备计算耗时。开启诊断时可查看 `PUSH_PREFILL_SOURCE_SYNC_BEGIN`
和 `PUSH_PREFILL_SOURCE_SYNC_END`。

推迟首批传输可能增加 TTFT 和源页占用时间，需同时对照 TPOT、吞吐和
`P.source_reuse_wait`。删除该开关或设为 `false` 并重启 P 即可恢复原发送时机。

### P 侧 HBM WRITE 后端（默认 aiv）

只在 P 的 `kv_connector_extra_config` 中增加 `push_backend`。保留现有的
`decode_endpoints`、分组、发送时机和并发设置。以下为合并到 P 配置的字段。

```json
{
  "npu_hbm_push": true,
  "push_backend": "aicpu"
}
```

D 保持 `npu_hbm_push=true`，不要配置 `push_backend`。K 服务无需改动。
省略该字段或使用 `"aiv"` 走原有的 AIV WRITE。显式选择后端要求 P 开启 HBM Push。
逐层、整段 Prefill 后发送、请求级传输和同层多请求合并共用此选择，包括单独提交的 MTP KV。

- **首次部署**。P 和 D 都要更新到支持 AICPU HBM WRITE 的 KVAF SDK。D 在注册时接受
  AICPU 的 28 字节 Jetty 描述符，原 AIV 的 32 字节握手仍可用。先排空请求并更新 D，
  再启动 P。不要用旧的固定依赖版本覆盖本地已更新的 SDK。
- **P 的构建**。在已加载 CANN 的容器中，使用包含新算子的 KVAF 源码。
  `bash "$KVAF_PD_SDK_ROOT/build.sh" npu --build-dir "$KVAF_PD_SDK_ROOT/build-npu" --jobs 4`
  会编译 Python 绑定并安装 AICPU 包。已有配套 KVIP 源码时也可从框架目录执行
  `bash scripts/build_kvaf_pd_a.sh --sdk-only --use-local-sources --with-decode-kernels`。
  仅重编 Python 绑定不能更新设备包。确保 `kvaf-aicpu-urma.tar.gz` 符合设备验签策略。
  P 缺少支持该后端的 SDK、设备入口或探测失败时，初始化会报错。
- **运行**。AICPU 在专用发送流上提交 URMA WRITE 并轮询各 Jetty 的完成记录。
  KV 仍走已注册的 HBM 地址。原有的生产 Event、源页保护、WRITE 上限和 D 端发布条件不变。
  CPU Pull 仍负责完整主 KV 页到 K 的传输。D 的计算、加载和卸载开关保持不变。
- **验证**。检查 P 的 `KVAF PD source initialized` 中的 `push_backend=aicpu` 及
  `HBM_WRITE_READY` 中的 `probe=remote_scratch_all_lanes_pass`。在 P 的 profiling
  中检查 `KvafAicpuBatchHbmWriteV1`。保持预热、请求、并发度和其他配置一致，
  对比输出、TTFT、TPOT、吞吐、发送等待和与传输重叠的 `MoeInitRoutingV3` 耗时。
  AICPU 的发包和轮询也有开销，收益需实测。回退时排空请求，只在 P 移除
  `push_backend` 或改回 `"aiv"` 并重启。

### 整个 Prefill 完成后按请求传输（默认关闭）

适用于 GLM 的 NPU HBM Push 和跨层通道复用部署。排空旧请求，先更新并重启 D，再更新并重启 P。
保留原来的端点、并行度、MTP、Decode 和 K 服务配置。以下字段合并进各自的
`kv_connector_extra_config`，已有同名字段直接替换。

D 侧启用请求协议，保留已有的 Decode 计算优先级设置。

```json
{
  "request_level_transfer": true,
  "diagnostics_requests": 0,
  "verify_kv": false
}
```

P 侧示例适用于 TP2 到 TP1、输入 130012 token 的对照测试。

```json
{
  "request_level_transfer": true,
  "push_contiguous_slab": true,
  "push_batch_size": 4,
  "push_target_write_mib": 40,
  "push_chunk_min_tokens": {"tokens": "full", "layers": 1},
  "optimize_push_request_plan": false,
  "diagnostics_requests": 0,
  "verify_kv": false
}
```

两端均要求 `npu_hbm_push`、`cross_layer_pull`。P 要求 `push_after_prefill`、
`optimize_push_dispatch`、`optimize_push_pipeline`、`optimize_push_scheduler`、
`optimize_push_completion` 和 `optimize_push_batch_write`。D 要求
`optimize_push_receive`、`optimize_push_control`、`optimize_cpu_pull` 和
`final_contribution_fast_path`。开启总开关后以上字段缺省时自动启用，显式关闭会导致配置校验失败。
P 只支持完整 prompt 和 `layers=1`，省略时自动采用示例中的分组。旧的
`optimize_push_request_plan` 需关闭。P 注册前检查每个 D 端点的协议能力。

- **分配**。P 的 Target 各层共用一块连续 HBM，层首地址按 2 MiB 对齐。
  NPU Push 始终逐层注册 MR，CPU Pull 默认逐层注册，可按下节配置合并。对齐填充不参与传输。
  MTP 仍单独分配。可在 P 单独启用 `push_contiguous_slab` 对照分配方式，
  在 CPU Pull 逐层提交时也可显式关闭它。连续分配本身不改变传输次数。
- **时机**。默认情况下，P 等到整个 prompt 的 Target 和 MTP 完成或 MTP 明确跳过，后台线程确认一次
  生产 Event。每请求、每个发送 TP 对目标 D 端点各发一次 `plan_transfer`、
  `complete_transfer` 和 `ack_transfer`。以 P TP2、D TP1、双 TP 发送为例，
  正常每请求分别为 2 次。种子事件未就绪时可追加一次请求级 `push_grant`。
  重试、CPU Pull 和异常处理另计。单帧上限为 16 MiB，支持分帧的端点可传输
  最多 128 MiB 的完整计划，详见[长上下文容量与请求级传输](#长上下文容量与请求级传输)。
- **数据**。只合并同一 P Worker 同批次、同一 D 端点、同一层和 MR 的已授权 WRITE。
  不等待后续请求凑批，不跨层提交。`push_batch_size` 范围为 1 到 4，默认 4，
  超过 2 时默认开启 `optimize_push_window`，显式关闭时每组最多 2 条。
  每次最多 4096 段。Target 另受 `push_target_write_mib` 限制，MTP 维持 8 MiB 上限。
  默认情况下，完整主 KV 页按原有 CPU Pull 路径进入 K，每个 Ready 单独确认并释放。
- **边界**。上述 TP2 示例中，带 Indexer 的 Target 层每个 TP 每条请求约 8.2 MiB，
  4 条请求最多 4068 段。16 MiB 放不下两条完整请求，40 MiB 可以容纳四条。
  实际合并取决于请求同批率、D 端点分布、页数和各层布局。控制消息数、SDK 调用数、
  传输字节数需分别比较。

检查 P 启动日志中的 `request_level_transfer=True`、Slab 字节数和各端点握手结果。
可继续用性能采集 Connector，按 `rpc_begin` 统计上述请求级 RPC。
保持预热、并发度和其余开关不变，对比 `push_batch_size=1` 与 `4` 的 TTFT、TPOT、
输出正确性、源页等待和 MTP 接受率。完整计算后才发起传输可能减少计算与传输重叠。
回退时先排空请求，在 P 删除总开关、`push_batch_size` 和 `push_contiguous_slab`，
恢复原分组及 WRITE 上限并重启，再在 D 删除总开关并重启。无需重编 KVAF SDK。

### 请求级 Plan 前移与 Decode 优先

以下片段用于修改现有的 `kv_connector_extra_config`，保留原脚本的端点、超时和其他配置。
新增选项默认关闭。先排空请求，更新并重启 D，再更新并重启 P。无需修改 K 或重新编译 KVAF、KVIP。

P 侧示例

```json
{
  "request_level_transfer": true,
  "optimize_push_address": true,
  "request_transfer_group_layers": 4
}
```

- `optimize_push_address` 把 HBM WRITE 偏移计算移到 P，同时合并源、目的两端都连续的传输段。
  D 在注册时返回相对布局，在每个请求的 Plan 中授予可写页和尾块槽位。P 结合本地 Block 表计算偏移。
  每个合并段最多 256 KiB，原有单次 WRITE 的字节和段数上限仍生效。CPU Pull 仍由 D 规划。
  如果 D 未通告 `source_push_v1`，P 在启动时拒绝启用该路径。
- `request_transfer_group_layers` 同时控制 Plan 与计算重叠、按组异步传输。
  `0` 保持计算完成后统一传输。正整数表示每组期望的 Target 层数。
  P 在最后一个 Prefill 分块绑定请求时提交一次完整 Plan，每组等计算事件和 D 的写授权都就绪后再传输。
  共享 CPU Pull MR 或交错 Resident 写入的层保持同组，组宽可能增大。MTP 始终等最后一次写入。
  缺少层回调的组等最终事件，临近 MTP 长度上限的批次沿用原传输时序。
  Plan、Complete、ACK 仍按请求和发送方计数。分组不会把多层 NPU WRITE 变成一次 SDK 调用。
- 两项可独立开启，均依赖两端的 `request_level_transfer=true`。P 保持 `push_after_prefill=true`、
  `optimize_push_request_plan=false` 和 `push_chunk_min_tokens={"tokens":"full","layers":1}`。
  新的分组参数仅改变请求级传输内部的发起时机。`cpu_pull_batch_layers` 仍单独决定 CPU Pull 的提交粒度。

D 侧示例

```json
{
  "request_level_transfer": true,
  "optimize_cpu_pull_pipeline": true,
  "cpu_pull_decode_budget_mib": 128,
  "optimize_decode_retire": true,
  "optimize_decode_incremental": true,
  "optimize_mtp_pipeline": true,
  "optimize_mtp_multistep_graph": true
}
```

- `cpu_pull_decode_budget_mib` 控制每个 D Worker 在 Decode 活跃期间允许同时在途的 CPU Pull 字节数，
  依赖 `optimize_cpu_pull`。`0` 关闭预算，空闲时沿用原并发限制。单组超过预算时允许独占提交，避免永久等待。
  以每 Token 656 字节、131072 Token 为例，完整一层为 82 MiB，四层约 328 MiB。
  128 MiB 仅用于对照，可能增加 TTFT。结合 `D.cpu_pull_admission_wait`、TTFT P99 和 TPOT P90 调整。
- `optimize_decode_retire` 合并已结束请求的 DDR 释放。单 DDR 槽池且支持后台执行时，复用 Put 线程处理
  最多一批待确认的释放。只有在计算和接收完成、SDK 释放成功后，槽位才能重新分配。
- `optimize_decode_incremental` 复用稳定批次的元数据和 Feedback 布局，更新变化的页。
  LIFetchV2 的填充开销同时不超过 25% 和 1 MiB 时，可将多个请求的反馈合并回传。
  请求重排、首 Token 回放等情况重新检查映射。缺省时自动启用 `optimize_decode_metadata`。
- `optimize_mtp_multistep_graph` 适用于 D 侧 TP1、原生 HBM Draft 层、固定宽度且已捕图的 GLM MTP。
  保持 Target 的 `FULL_DECODE_ONLY` 与 Draft 的 `enforce_eager=true`。首步按原路径执行，
  后续步骤合入一个图。例如 MTP3 的第 2、3 步合并回放。首 Token 回放或图规格不匹配时走原路径。
  D 侧 LIFetchV2 仍只支持 MTP2 和 MTP3。P 侧 MTP1 保持原配置。
  缺省时自动启用 `optimize_mtp_step` 和 `optimize_mtp_launch`。额外的图和固定缓冲会占用 HBM。
  启动时检查 `KVAF PD MTP graph captured`，压测时检查 `KVAF PD MTP graph replay`。

建议固定输入、命中率和并发，逐项对照。先测 P 侧偏移计算与 D 侧释放，再测分组、预算和增量更新，
最后单独测 MTP 图。每轮核对输出、接受率、传输完成数和 HBM 峰值。回退时先将 P 端新增选项恢复为
`false` 和 `0`，再恢复 D 端选项，排空请求后依次重启。

### 请求级 CPU Pull 多层合并提交

在 `scripts/p_start.sh` 和 `scripts/d_start.sh` 的 `kv_connector_extra_config` 中，
将 `cpu_pull_batch_layers` 同时设为 `2` 或 `4`。默认值 `1` 保持逐层提交。
两端必须一致，旧版本缺少此字段时按 `1` 处理。切换前排空请求，先重启 D，再重启 P。
无需更新 KVAF SDK、KVIP 或 K 服务。

| 配置 | 作用范围 |
| --- | --- |
| P、D 的 `request_level_transfer=true` | 等完整 Prefill 就绪，按同一请求、同一来源和同一 CPU MR 组合 Target 主 KV 整页。 |
| P 的 `push_contiguous_slab=true` | 从已有连续 HBM 切出每组共享的 CPU 注册视图，源偏移为层起点相对组基址的偏移加层内页偏移。无需重新打包 KV。 |
| D 的 `optimize_cpu_pull_pipeline=true` | 启用独立 Lane、独占槽位的事件省略和延迟发布。手工配置时这三项及其依赖均须开启。 |
| D 的 `cpu_pull_reserve_batch_layers` | 控制一次准入预留的逻辑层数。每次至少预留一整个 SDK 事务需要的槽位。 |
| D 的 `cpu_pull_publish_batch_layers` | 控制一次挂载多少层的 DDR 地址，可独立于 SDK 提交层数设置。 |

P 按层号将相邻 Target 层注册到同一 CPU MR，组间交替使用两条 Lane。D 为组内每层
从原有 DDR 分区分配独立的键，整组共用一次 Ready、Prepare、Submit、Wait 和 Commit。
确认成功后按原层次拆分地址表，全部目录和 HBM 写入就绪后才放行 Decode。
NPU Push 的逐层视图、索引、尾页回放、Resident 直推和 MTP 沿用原路径。
`push_batch_size` 仍控制同层 WRITE 的请求数，`push_chunk_min_tokens.layers` 仍为 `1`。

单次最多 4096 段。以 78 个需要卸载的 Target 层、每页 128 token 为例，
130012 token 每层有 1015 个完整页和 92 个尾部 token。每个完整页对应一段。

| 每组层数 | 满组段数 | 每请求预计 CPU Pull 提交次数 |
| --- | --- | --- |
| 1 | 1015 | 78 |
| 2 | 2030 | 39 |
| 4 | 4060 | 20（19 组四层和 1 组两层） |

超过段数上限时按层拆分，例如每层 1040 页时，四层分为三层和一层。单层超过
4096 页时继续使用原有的分批提交和逐批发布。没有完整页或已走 Resident 直推的请求
无需 CPU Pull。合并减少控制往返和 SDK 事务数，KV 字节数保持不变，底层可能拆成多条 READ。

用两端启动日志核对 `cpu_pull_batch_layers`，并检查 P 的 `cpu_mrs`。保持预热、
并发和请求分布一致，按 `1 → 2 → 4` 比较每请求 `D.cpu_submit` 事件次数、Lane 等待、
TTFT 和 TPOT P99。回退或切换分层模式前，两端同时改回 `1` 或删除该字段。

### 短请求主 KV 直推 D 的驻留页

仅在 D 的 `kv_connector_extra_config` 中增加 `"optimize_resident_direct_push": true`，
默认关闭。P、D 的 `request_level_transfer` 必须一致。两端都使用
`npu_hbm_push=true`、`cross_layer_pull=true`、`diagnostics_requests=0` 和
`verify_kv=false`。D 需要 `optimize_push_receive=true` 和 `optimize_push_control=true`。
性能采集 Connector 仍可使用。

| 模式 | 两端设置 | P 何时可以发送 Target 主 KV |
| --- | --- | --- |
| 请求级 | `request_level_transfer=true` | 沿用上节配置，完整 Prefill 和 MTP 完成后发送。 |
| 分层 | `request_level_transfer=false` | P 设置 `push_after_prefill=false`，在达到 token 阈值的帧内按层异步发送。 |

从请求级切到分层时，在两端删除 `cpu_pull_batch_layers`，在 P 删除 `push_batch_size`，关闭 `optimize_request_completion_queue`
和 `optimize_prefill_transfer_balance`。D 关闭 `optimize_cpu_pull_deferred_publish`、
`optimize_cpu_pull_fence_elision` 和 `optimize_cpu_pull_lane`，删除 `cpu_pull_prepare_depth`
及 `cpu_pull_reserve_batch_layers`，恢复默认值 1。下面是 P 分层示例的增量配置，
需保留已有的端点列表等配置。

```json
{
  "request_level_transfer": false,
  "npu_hbm_push": true,
  "cross_layer_pull": true,
  "optimize_push_dispatch": true,
  "optimize_push_pipeline": true,
  "optimize_push_scheduler": true,
  "optimize_push_request_plan": false,
  "push_after_prefill": false,
  "push_chunk_min_tokens": {"tokens": "full", "layers": 1}
}
```

`"full"` 表示在最后一个 Prefill 计算分段中按层发送整个 prompt。
如需更早传输，保持 `optimize_push_request_plan=false`，将 `tokens` 改为 128 的正整数倍，
如 8192。非最终分段仅发送
新增完整页，最终分段补齐剩余页和有效尾部。`layers` 控制 P 的控制面组批，
可设为 4，与 D 的 `hbm_group_size` 独立。四层交错时，由一层负责写入整组主 KV，
它必须等四层生产事件全部完成。其他层的 Indexer 等数据可以按原有策略调度。

D 分层示例在 `kv_connector_extra_config` 设置以下字段，长请求保留原有 CPU Pull。

```json
{
  "request_level_transfer": false,
  "optimize_resident_direct_push": true,
  "npu_hbm_push": true,
  "cross_layer_pull": true,
  "optimize_push_receive": true,
  "optimize_push_control": true,
  "optimize_cpu_pull": true,
  "final_contribution_fast_path": true
}
```

D 的 `kvaf_config` 需要启用变长驻留。已有正阈值时沿用原值，以下示例仅列出相关字段。

```json
{
  "resident_threshold": 32768,
  "logical_history_to_target_ratio": 5,
  "hbm_group_size": 4
}
```

D 沿用调度器的驻留判定。按 `min(输入 token 数 + max_tokens, max_model_len)` 与
`resident_threshold` 比较，等于阈值也驻留。MTP 前瞻额外预留页，不改变判定。
以最大输出 1024、最大模型长度 133120 为例，同一批请求可以走两条路径。

| 输入 token 数 | D 的判定 | Target 主 KV 传输 |
| --- | --- | --- |
| 31744 | 32768，驻留 | P 将全部有效 token 直接写入 D 预留的 HBM 页，跳过 K 的 CPU Pull、DDR 目录发布和首次回读。 |
| 31745 | 32769，卸载 | 完整页仍由 CPU Pull 写入 K，尾块走原来的 D 侧接收区。 |

Indexer、Scale 和 MTP 沿用原有传输。D 建链时注册驻留页池，按请求只下发 prompt
占用的页号。P 按实际块表取数，SDK 沿用已注册内存的 UBA 与字节偏移映射。
单层布局复用 P 原始主 KV。四层交错布局由 P 在发送流上按 D 的层序打包，
每个包含四层组的发送通道额外保留不超过 `push_target_write_mib` 的打包缓冲区，
另有取数临时开销。写入可分批，最后一页仅传有效字节。D 收齐全部 TP 和层的
完成确认后才开放 Decode。长请求仍依赖 K，须保留 K 服务和 DDR 配置。

P、D 更新到相同的框架版本后，先启动 D，再启动 P。检查 D 启动日志中的
`optimize_resident_direct_push=True` 和 P 日志中的 `resident_write_groups` 非零。
可用 `detail` 采集对照同一 generation 的 Plan 与 WRITE。驻留请求的所有 Target
Plan 应有 `count.cpu=0`，长请求的完整页仍有 `connector.pull.cpu`。
回退时排空请求，将 D 开关置为 `false`，按相同顺序重启两端重新注册。

### D 侧 CPU Pull 完成与 DDR 目录分批发布

在 P 和 D 已启用 `request_level_transfer=true` 的部署中，仅在 D 的
`kv_connector_extra_config` 增加以下配置。保留现有的 `decode_compute_priority=true`、
`optimize_cpu_pull_prepare=true` 和 `optimize_cpu_pull_publish=true`。

```json
{
  "optimize_cpu_pull_deferred_publish": true,
  "cpu_pull_publish_batch_layers": 8
}
```

- `optimize_cpu_pull_deferred_publish` 默认关闭。开启后，D 确认每层完整主 KV 页的
  CPU Pull 及 Commit，并在 Runtime 锁外读取、校验 SDK 返回的地址。D 将键和地址
  暂存在该请求的传输计划中，随后可释放接收通道并确认本次 Ready。P 仍须收到原有
  完成证明才能复用源页。此时 D 尚未允许 Decode 读取该请求。
- `cpu_pull_publish_batch_layers` 为正整数，默认 8。累计够一批时，下一次同一计划
  的 CPU Prepare 在已取得的 Runtime 锁内挂载一批目录。完整 `complete_transfer`
  校验通过后按相同上限排空剩余目录，每批之间释放锁。最后一批无需凑满。
  设为 1 仍使用延迟发布，超过有效层数时由完成阶段统一挂载。层数只控制目录发布，
  不改变 P 的分层配置、SDK 数据提交次数、地址映射、MTP 或 Decode 计算。
- 单层需要多个 CPU Pull 批次时，该层沿用逐批发布，保证下一批可校验已提交的页前缀。
  取消和失败仍须等已发起的传输完成或安全终止，再回收已分配的页。
  D 继续检查整份请求的所有贡献和目录，全部通过才交给 Decode。

开启 `decode_lock_log_interval` 后，可从 `KVAF_PD_RX_LOCK` 查看
`cpu_publish_batch_calls` 和 `cpu_publish_batch_max_us`。前者统计实际挂载批数，
`cpu_publish_calls` 统计单独进入发布临界区的次数。结合 `D.cpu_lane_wait`、
`D.cpu_publish_wait`、Target 和 Sample/MTP 入锁时间、TTFT 和 TPOT 对比关闭、4 层与
8 层。回退时排空请求，在 D 关闭 `optimize_cpu_pull_deferred_publish` 并重启 D。

### D 侧 CPU Pull 与 Decode 并行

两项优化默认关闭，可以分开验证。P 和 D 均需开启 `request_level_transfer`，D 还需
开启 `optimize_cpu_pull_prepare` 及其依赖。仅在 D 的 `kv_connector_extra_config`
中合入以下字段，现有的目录发布层数、Decode、MTP 和 P 端传输配置保持不变。

```json
{
  "optimize_cpu_pull_fence_elision": true,
  "optimize_cpu_pull_lane": true,
  "cpu_pull_prepare_depth": 1
}
```

- `optimize_cpu_pull_fence_elision` 在启动同步完成后检查 PD 独占 DDR 池。仅当完整
  请求的 Target 层只有一个 CPU Pull 批次、目录为空且已从该池独占预留整页时，
  才跳过该次预留对 Decode 计算事件的等待。此操作不确认其他任务的计算事件。
  其他情况沿用已有的事件同步和复用规则。D 空跑时在原流上恢复图输入的无效行，
  防止重读上一批的目录。请求释放前仍等待计算结束，仍需确认 DMA 完成和 Commit
  才能发布地址。失败且无法确认终止的传输继续保留槽位。
- `optimize_cpu_pull_lane` 允许同组下一笔请求在上一笔传输期间预留 DDR 槽位，
  并在需要时等待计算事件。接收线程先释放 Runtime 锁和事件等待权，再等待该组的
  SDK 通道（Lane）。取得通道后复核归属，SDK Prepare、Submit、Wait、Commit 以及
  异常恢复仍在原通道内完成。每条通道同时最多执行一笔 SDK 事务。
- `cpu_pull_prepare_depth` 为每条通道**额外**允许的预备任务数，取值 1 到 4，
  默认 1。增加深度会提前占用更多 DDR 槽位。关闭通道优化时删除该字段或设回 1。

固定预热、并发度和目录发布层数，分别比较两项关闭、仅开第一项、仅开第二项、
两项同时开启。设置正数 `decode_lock_log_interval` 后，查看 `KVAF_PD_DECODE_LOCK`
中累计的 `cpu_fence_elided_total`（跳过）和 `cpu_fence_fallback_total`（回到
原事件路径）。在详细性能采集中，`D.cpu_prepare_queue_wait` 记录等待预备名额的
时间，`D.cpu_lane_wait` 和 `D.cpu_lane_hold` 分别记录等待和持有通道的时间。
结合 `D.compute_dependency_wait` 和 `D.control.pull.cpu` 比较，重叠区间不能相加。
优先核对输出、TPOT、MTP 接受率及吞吐，再看 TTFT。排空请求后可在 D 删除这三个
字段并重启回退，无需重编 KVAF SDK。

### D 侧按请求分批预留 DDR 槽位

当 P、D 已开启 `request_level_transfer`，且 D 已开启 `decode_compute_priority`、
`optimize_cpu_pull_prepare`、`optimize_cpu_pull_fence_elision` 和
`optimize_cpu_pull_lane` 时，在 D 的 `kv_connector_extra_config` 中增加以下字段。

```json
{
  "cpu_pull_reserve_batch_layers": 8
}
```

- 取值为正整数。默认值 `1` 保持逐层预留。大于 1 时，启动时检查 PD 独占 DDR 池。
  D 按同一请求、同一来源的传输计划顺序分组，只包含一次 CPU Pull 即可覆盖完整
  主 KV 页的 Target 层。没有完整页、MTP、其他 TP 贡献以及需要多批 Pull 的层
  沿用原路径。最后一组不必凑满，层数大于等于有效层数时整组预留。
- 每组首个 Ready 到达后，D 在一次 Runtime 准入中按各层原来的区域分别取槽。
  其余层到达时直接领取。以 78 个符合条件的 Target 层为例，设置为 8 时预留准入
  从 78 次降至 10 次。SDK Prepare、Submit、Wait、Commit 的合并宽度由两端的 `cpu_pull_batch_layers` 控制。
  `cpu_pull_prepare_depth` 继续控制每条 Lane 的预备任务数，`cpu_pull_publish_batch_layers`
  独立控制目录发布。已预留的槽位在 Commit 和发布前对 Decode 不可见。
- 分配失败时归还本批尚未领取的槽位。取消时等已启动任务排空后回收未使用槽位。
  已经领取的槽位沿用原有的 DMA 完成、Abort 和异常恢复规则。
- 固定预备深度和发布层数，建议从 4 或 8 层开始对照。较大的批次会更早占用 DDR，
  也可能延长单次持锁时间。开启 `decode_lock_log_interval` 后，查看
  `KVAF_PD_RX_LOCK` 的 `cpu_reserve_batch_calls`、`cpu_reserve_batch_max_us`
  和 `cpu_prepare_max_us`。`cpu_reserve_calls` 仍统计逐层取槽，已命中预留的层不会
  重复进入计算事件检查。同步比较 TPOT、MTP 接受率、TTFT 和 `D.control.pull.cpu`。
  回退时排空请求，在 D 删除该字段或改回 `1` 并重启。P 和 KVAF SDK 无需变更。

### P 侧独立完成与传输负载选路

两项优化默认关闭，均要求 `request_level_transfer=true`。如果 P 和 D
已经启用请求级传输，只需在 **P** 的 `kv_connector_extra_config` 中增加以下两项。
保留原来的 `push_batch_size`、WRITE 上限、计算配置和 D First 顺序。

```json
{
  "optimize_request_completion_queue": true,
  "optimize_prefill_transfer_balance": true
}
```

- **P0 独立完成**。同端点、同层的请求仍可合并 WRITE。每个请求在自己的
  Target 和 MTP 层全部完成、CPU Pull 释放且 D 确认整份传输后，独立通知 P。
  原生请求结束和传输确认都到达时才报告发送完成。各 TP 仍由 vLLM 汇总。
  同一物理源的 Ready 保持 FIFO，共用前缀页在最后一个读者完成前仍受保护。
  传输结果未知时保留源块并上报异常。明确失败且已确认停止的 WRITE 沿用 D 侧失败清理流程。
  空轮询只检查完成队列，涉及写入的调度仍检查地址冲突。
- **P1 同分选路**。要求单机 P、内部 DP 大于 1、MP 后端、单 API 进程且开启统计。
  不支持外部或混合负载均衡、弹性 EP 及 `--disable-log-stats`。
  只在原生最低分并列时比较预计传输排空时间。显式 rank 和池化请求走原生选路。
  详见[负载估算和边界](kvaf_pd_prefill_dp_balance.md#kvaf-请求级传输的可选同分选路)。

检查每个 P Worker 的 `KVAF PD source initialized` 行。开启 P1 时，API
进程还会打印 `KVAF Prefill DP transfer tie-breaking enabled`。
建议在相同预热、请求速率和并发下比较全关、仅 P0、P0 加 P1 三组。
记录各 rank 接收与完成数量、前缀命中率、源块等待、TTFT、TPOT、MTP
接受率和失败数。排空请求后可单独关闭任一开关并重启 P，无需重编 SDK。

### P 侧按请求申请 Target 传输计划（默认关闭）

在上面的 P 侧调度配置中保留 `optimize_push_scheduler=true` 及其前置开关。
在 `kv_connector_extra_config` 中设置以下两项。

```json
{
  "optimize_push_request_plan": true,
  "push_chunk_min_tokens": {"tokens": "full", "layers": 1}
}
```

每个 P 端 TP 贡献者在最后一次 Prefill 调度中向目标 D 申请一次完整 Target 计划。
例如 78 个 Target 层、P TP2 对 D TP1 且 `source_tp0_only=false` 时，正常情况共
2 次 Target Plan。MTP 独立申请。CPU Pull、WRITE、分组完成和 ACK 保持各自的确认流程。
`layers` 控制异步数据分组，先用 1 做对照，再试 4。后续组只在收到同一计划、组内
生产事件完成且前序依赖满足时发起传输。每层使用自己的 MR 和任务标识。
`push_target_write_mib` 继续限制单次 Target WRITE 的大小。

先更新 D 并按上节启用接收优化，再更新 P。D 无需添加此选项。检查每个 P Worker 的
`request_plan_peers` 是否等于支持此能力的 D 端点数。在 detail 采集中按
`connector.plan_request` 的 `rpc_begin` 计数，重试会增加次数。
旧端点、诊断请求或预估超出控制帧上限时沿用原有分组或逐层方案。
已发出的计划只允许携带相同任务标识重试。关闭该开关即可恢复原有发送策略。

### P 侧源 KV 复用等待

在 P 的 `--kv-transfer-config` → `kv_connector_extra_config` 中单独加入
`"optimize_source_reuse": true`，默认关闭。要求 `npu_hbm_push=true`、
`cross_layer_pull=true`、原生非混合 GLM DSA、eager MTP1、
`enable_dsa_cp=false` 和 `c8_enable_reshape_optim=false`。
保留现有的前缀缓存、发送调度和 chunk 阈值。排空流量后重启 P，
检查 `KVAF PD source initialized` 中的 `optimize_source_reuse=True`。
D 和 K 无需调整，无需重编 SDK。删除该字段或设为 `false` 可回退。

P 在可能覆盖物理页前检查在途读取。原生清零和复制按目标页同时检查 Target 和
MTP。进入 eager Prefill 后再用更新后的块表检查实际写入，忽略原生填为
`-1` 的 Target 填充槽。MTP 保留独立的槽位校验。空调度仅回收已完成读任务，
空闲 DP 的 dummy 仅在确认 Target 和草稿都不写 KV 时跳过等待。
图回放、抢占恢复和无法证明写入范围的路径保留保守等待。完成确认前不释放源页。

固定预热、输入、并发、TP/DP 和采集参数，仅切换这一项。先核对输出、
错误率、TPOT、全局 TPS 和 MTP 接受率，再对比单 chunk、多 chunk 的 TTFT
中位数与 P99。用 [detail 采集](kvaf_pd_performance_tool/IMPLEMENTATION_STATUS.md#73-p-计算与发送准备)
区分同一请求各 TP 的执行入口时间差、DP 协调耗时和绑定前的源页等待。
只看到 `P.production_wait` 变短不足以确认端到端收益。

### P 侧空闲图回放与 Target 发送流水线

两个开关均默认关闭，只在 P 的 `kv_connector_extra_config` 中配置。已有
`npu_hbm_push` 和 `cross_layer_pull` 都要开启。下面只列出相关字段，
合并到当前配置中，保留端点、前缀缓存和 chunk 阈值。

```json
{
  "optimize_source_reuse": true,
  "optimize_idle_source_reuse": true,
  "optimize_push_dispatch": true,
  "optimize_push_pipeline": true
}
```

- `optimize_idle_source_reuse` 依赖 `optimize_source_reuse`。仅对原生空闲 DP
  的运行时 FULL 回放生效。确认 SFA 和 Indexer 都使用原生屏蔽槽位、eager
  MTP1 不写 KV 后，只回收已完成的读任务并检查错误。原生 DP 投票、图回放和
  EP 通信照常执行。预热、捕图、强制 Attention、真实请求图回放和无法确认的
  布局仍保留等待。启动日志 `KVAF PD idle source reuse` 的 `full_graph=True`
  表示已满足条件。
- `optimize_push_pipeline` 依赖 `optimize_push_dispatch`。P 初始化时预启动发送线程，
  需要访问 NPU 的线程各绑定一次设备。设备绑定失败会中止初始化。线程数上限不变，
  空闲时也会保留这些线程。每个 Target 源组和 D 端点默认最多有两个已发起的任务。
  前一层 CPU Pull 未返回时，可提前处理另一层
  的 Plan 和 WRITE。同一物理 CPU 源仍只允许一个未释放的 Ready，同一层的下一
  chunk 仍等待上一块 Complete。WRITE 和 CPU Pull 均确认后才能正常完成，
  未解决的失败会阻止后续源页复用。线程预算、MTP 独立通道和 D 的计算配置保持不变。

排空流量后只重启 P，在 `KVAF PD source initialized` 中核对两个开关。
建议用相同的预热、输入、并发和采集配置，先单开空闲优化，再叠加流水线。
在 P 的 `detail` 记录中对比 `P.idle_source_wait`、`idle_source_skips`、
`P.executor_wait`、`P.cpu_join_wait` 和 `connector.pull.cpu`。
`P.cpu_deferred` 表示异步等待区间，可与下一层传输重叠，不能当作直接节省的 TTFT。
关闭采集后复测客户端 TTFT、TPOT、TPS 和 MTP 接受率。回退流水线时一并关闭
`optimize_push_scheduler`、`optimize_push_completion` 和 `optimize_push_window`。

排查停顿时可仅在 P 端设置 `diagnostics_requests=1`，保留 `verify_kv=false`。
按 `generation`、`worker`、`layer` 和块范围查看 `PUSH_TARGET_SOURCE_SYNC_BEGIN`
及 `PUSH_TARGET_SOURCE_SYNC_END`，确认生产 Event 等待是否返回。采用异步确认的
Target 任务在 WRITE 返回后记录 `PUSH_PIPELINE_ISSUED`，其中 `cpu_pending`
表示此刻 CPU Pull 是否仍在执行或排队。按 `job` 对照 `PUSH_COMPLETE_BEGIN`
和 `PUSH_COMPLETE_END`，检查完成确认是否返回。仅有在途记录不能证明传输成功。
正式压测将 `diagnostics_requests` 恢复为 0。

### P 侧 Target Push 就绪调度

仅在 P 的 `kv_connector_extra_config` 配置。已有 Push 流水线的部署只需新增
`optimize_push_scheduler`。默认关闭，依赖以下开关和原生 Prefill 物理块跟踪。

```json
{
  "npu_hbm_push": true,
  "cross_layer_pull": true,
  "optimize_push_dispatch": true,
  "optimize_push_pipeline": true,
  "optimize_push_scheduler": true
}
```

每个参与发送的 P Worker 增加一个后台线程，按提交顺序等待 Target 层的生产
Event。同层所有请求和端点共享一次成功的等待。Plan 在源就绪后才发出，减少
发送线程等待 Event 的时间，也会减少同层 Plan 与计算的重叠。单请求、低并发
或使用多个生产流时应单独比较 TTFT。

每个源组在同一端点内轮转已就绪的请求，按请求和 generation 单独跟踪 Target
源块。不同请求可预发同一层，同请求同层的后续 chunk 仍须等前一块 Complete。
每个源组和端点默认最多两项在途，物理 CPU 源同时最多一个 Ready。CPU Pull 已释放
Ready 且 WRITE 已返回时，原发送线程池中的空闲线程即可处理队首 Complete，
即使另一线程已开始下一层 WRITE。需要在发送线程全部占用时继续处理确认，
可开启下文的独立完成队列。任务按发起顺序确认，失败保留源块并上报。
MTP 沿用独立队列。无需修改 D、K 或重编 SDK。

排空流量后重启 P，在 `KVAF PD source initialized` 中确认
`optimize_push_scheduler=True`。同一负载下对比 `detail` 的
`P.ready_queue_wait`、`P.executor_wait`、`P.production_wait` 和
`connector.pull.cpu`。关闭采集后复测客户端 TTFT、TPOT、TPS、MTP 接受率及输出。

#### Target 完成队列和在途窗口

P 侧 `kv_connector_extra_config` 可独立开启以下两项，均默认关闭，均要求
`optimize_push_scheduler=true`。

- `optimize_push_completion` 在每个参与发送的 P Worker 内共享最多 4 个控制线程。
  每个源组到每个 D 端点按发送顺序处理 Complete。队首的 WRITE 和 CPU Pull 均已
  完成时，可以在后续层的 Plan 或 WRITE 期间发出确认。仅写 Indexer 或本次没有
  数据的 Target 贡献者也走完成队列，不生成额外的 CPU Ready。MTP 沿用原通道。
- `optimize_push_window` 将每个源组到每个 D 端点的 Target 在途上限从 2 提到 4。
  有就绪任务即可发送，不等窗口填满。Plan 仍逐项发送，物理 CPU 源同时最多
  一个 Ready。同一请求同一层的下一块必须等窗口内上一块确认完成。

源块仅在确认成功后可复用。检测到 CPU Pull 异常时，相关通道停止发起新任务，
已开始的任务仍须收尾。其他端点继续独立调度。

建议先单开完成队列，再叠加窗口。保持并发、前缀预热和采样条件一致，按单块和
多块请求分别比较 TTFT P50/P99、TPOT、TPS 和接收端等待。扩大窗口可能增加
D 接收压力和 P 源块占用。TPOT 回退时先关闭窗口。回退整个调度器时，同时移除
上述两项和 `optimize_push_scheduler`，排空流量后重启 P。

### P 到 D 的 HBM WRITE Push

在 P 和 D 的 `--kv-transfer-config` → `kv_connector_extra_config` 同时设置
`"npu_hbm_push": true`。默认值 `false` 使用 D 发起的 NPU Pull。开启前，用下文的
本地源码构建命令在 P、D 分别构建含 HBM WRITE 接口的 KVAF，并将启动脚本指向各自的产物。
启动顺序为 K、D、P、Proxy。P 访问 D 的固定控制端口，D 也要能访问 P 通告的动态 SDK 端口。
P 日志中的 `HBM_WRITE_READY` 表示目标端验证了各启用 Jetty 写入的 HBM 探测数据。

本层的源 Event 就绪且 D 确认目标页可写后，P 使用独立 Stream 写入 Indexer、Scale、
MTP 和主 KV 尾块。每次原生 WRITE 调用默认最多提交 8 MiB，
并发由注册通道及原生传输队列处理。`"decode_priority_pull": true` 管理 D 侧 NPU Pull 的准入。
完整 Target KV 由 K CPU Pull 提交到 DDR，可与 HBM WRITE 并行。D 收齐写入确认及 DDR
提交后发布 KV。传输结果未确认时，P 和 D 保留对应的源页和目标页。

如需在整层就绪后尽量一次写入，在 P 的 `kv_connector_extra_config` 中合入以下字段，
保留原有的 `decode_endpoints` 和其他设置。

```json
{
  "npu_hbm_push": true,
  "cross_layer_pull": true,
  "push_chunk_min_tokens": {"tokens": "full", "layers": 1},
  "push_target_write_mib": 16
}
```

`tokens` 决定发送时机，`layers` 控制元数据合组。`push_target_write_mib` 单独限制
P 侧每次 Target WRITE 的字节数，取 1 到 64 的整数，单位 MiB，默认 8。
同一请求、TP 贡献者、层和传输区间内，属于同一注册内存和目标的地址段在字节上限内且
不超过 4096 段时一次提交。超过限制时按原顺序分批。MTP 仍按 8 MiB 分批，
CPU Pull 和 D 侧发布流程保持不变。

例如 P TP2、D TP1、输入 130012 token 时，带 Indexer 的 Target 层每个 TP 的写入量
略大于 8 MiB。保持 `tokens="full"`，将上限从 8 调到 16，每个 TP 的 WRITE 由两次
变为一次。可在 P 设置 `diagnostics_requests=1`，按 `worker` 和 `job` 统计
`PUSH_WRITE_BEGIN` 的次数、`segments` 和 `bytes`，核对 `PUSH_WRITE_END` 的状态。
调整此上限只需排空后重启 P，移除该字段即可恢复 8 MiB。

### P 侧同层多请求合并 WRITE（默认关闭）

在 P 的 `kv_connector_extra_config` 中保留 `npu_hbm_push`、`cross_layer_pull`、
`optimize_push_dispatch`、`optimize_push_pipeline` 和 `optimize_push_scheduler`
为 `true`。首次验证建议用以下字段。D 沿用支持 Target 合组的配置，检查 P 启动日志中
`target_batch_peers` 与支持该能力的 D 端点数量一致。

```json
{
  "optimize_push_batch_write": true,
  "optimize_push_request_plan": false,
  "push_chunk_min_tokens": {"tokens": "full", "layers": 1},
  "push_target_write_mib": 24
}
```

同一个 P Worker 在同一调度批次内，将同一 Target 层发往同一 D 端点、
同一注册区的已授权地址列表合并为一次 KVAF `batch_write`。沿用该层的 WRITE 流和
PA 偏移映射。只拼接描述符，无额外 KV 拷贝，不等待下一批请求。每个请求保留独立的
Plan、CPU Pull Ready、Complete 和 ACK。MTP、K 服务和 D 端计算均沿用原路径。

- `layers` 控制同一请求的元数据合组，跨请求 WRITE 始终逐层执行。每个源组按
  请求数乘以组内层数占用窗口，默认 2 个槽，`optimize_push_window=true` 时为 4 个槽。
  例如同一源组分到 2 层时，4 个槽最多合并 2 条请求。组内请求共享完成等待，
  慢请求可能延迟同组源块的复用。
- 每次 WRITE 最多 4096 段，且不超过 `push_target_write_mib`。按完整请求分组，
  单个请求超限时继续按原逻辑拆分。诊断请求、未授权或需要多批地址的任务独立处理。
  不支持 Target 合组的端点沿用逐层 RPC。完成状态不确定时保留源块并上报错误，不重发 DMA。
- P TP2、D TP1、130012 token 的带 Indexer 层，两条请求每个 TP 合计约 16.4 MiB，
  16 MiB 上限无法合并，24 MiB 可容纳两条。实际命中取决于同一 P Worker 的请求分布。
  对照测试固定相同的写入上限，只切换 `optimize_push_batch_write`。在 detail 采集中，
  合并的 `connector.push_write` 仍按请求记录，每组共享 `write_id`，
  `write_requests` 表示该次 SDK 调用的请求数。只统计 `kind=phase` 的成功记录，
  按 `write_id` 去重。采样率低于 1 时仅代表采样覆盖的组。

回退时关闭 `optimize_push_batch_write`，恢复原写入上限并排空重启 P。

启用 P 的 Prefill overlap 时，后续 chunk 根据 Target 和 MTP 的物理 KV 块写入范围决定
是否等待在途传输。同一层的发送按 chunk 顺序推进。若下一次写入会复用仍在传输的源页，
P 在写入该页前等待完成。

排查 MTP Push 时，设置 `diagnostics_requests=1`、`verify_kv=false` 可观察
`PUSH_MTP_SOURCE_SYNC_BEGIN`、`PUSH_MTP_SOURCE_SYNC_END` 和 `PUSH_WRITE_BEGIN`。
其中 `event_origin` 标出 Event 的记录位置，`elapsed_ms` 记录 Host 等待耗时。
逐层传输时，`npu_hbm_push_mtp_host_sync` 默认 `false`。将其设置为 `true` 可把 MTP 的 Event 等待移到
准备地址计划之前，用于对照等待顺序。

先用两侧的 `diagnostics_requests=1`、`verify_kv=true` 验证请求数据，
输入可取 `130047` token 来覆盖尾块。恢复日常日志配置后，在相同硬件与输入计划下分别跑
Pull 和 Push。在 D 已有请求 Decode 的情况下叠加 Prefill Push，先核对 TPOT P95/P99、
有效波次的全局 Decode TPS 和实际 Decode batch，再比较 TTFT P99。

### K 宿主机指定 UB 设备与 NUMA 绑定

以下按 D 模板的端口举例。K1 和 K2 的 UB 设备、EID 和 NUMA 绑定请按各自的实际拓扑填写。

| K1 端口 | `--ub-device` | `--eid-index` | Gather |
| --- | --- | --- | --- |
| `38997` | `udmac0d1e3` | `0` | `8` 线程预算，`active` |
| `38999` | `udmac1d1e3` | `0` | `8` 线程预算，`active` |
| `38995` | `udmac0d1e2` | `0` | `8` 线程预算，`active` |
| `38996` | `udmac1d1e2` | `0` | `8` 线程预算，`active` |

直连配置使用下列四个端点。K2 按现场的 UB 设备、EID 和 NUMA 拓扑填写同样的四个端口。旧的两端点模式可使用既有 K 启动脚本和协调器，同时将 D 的 `cpu_addresses` 改为共享端口映射，并设置 `initialization_coordinator`。

在 K1 的 KVAF 源码目录执行以下命令。`cpu_service` 指向本说明固定 KVAF 版本的构建产物。示例沿用现场的 `build-cpu` 路径，使用第 3 节的构建产物时改为 `./build-hostcpu-k/runtime/kvaf_cpu_service`。

```bash
lscpu -e=CPU,SOCKET,NODE
numactl --hardware

cpu_service=./build-cpu/runtime/kvaf_cpu_service
numa0=0  # 按第一块 UB 设备所在的 NUMA 节点修改
numa1=1  # 按第二块 UB 设备所在的 NUMA 节点修改
numa2=0  # 按第三块 UB 设备所在的 NUMA 节点修改
numa3=1  # 按第四块 UB 设备所在的 NUMA 节点修改
log_dir="/home/c00612283/pd-pool-logs/k1/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$log_dir"

start_k_service() {
    local node=$1 port=$2 device=$3
    nohup numactl --cpunodebind="$node" --membind="$node" \
        "$cpu_service" --listen 0.0.0.0 --port "$port" \
        --ub-device "$device" --eid-index 0 \
        --gather-threads 8 --gather-mode active --memory-page-mode default \
        > "$log_dir/kserver_${port}.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$log_dir/kserver_${port}.pid"
}

start_k_service "$numa0" 38997 udmac0d1e3
start_k_service "$numa1" 38999 udmac1d1e3
start_k_service "$numa2" 38995 udmac0d1e2
start_k_service "$numa3" 38996 udmac1d1e2

ss -lntp | grep -E ':(38995|38996|38997|38999)[[:space:]]'
```

`--ub-device` 和 `--eid-index` 选择 UB 端点。`numactl` 限制进程及其 Gather 线程的 CPU 调度范围，以及 DDR 分配的 NUMA 节点。`--gather-threads 8` 是线程预算，`active` 表示主动轮询。手工启动后确认每个端口的监听 PID 与对应的 `.pid` 一致，并检查各自日志中的 `LISTEN`。D 初始化后可用 `numastat -p <PID>` 核对 DDR 的实际分布。

## 5. D 侧变长驻留、HBM 布局与 Decode 逐层预取

当前启动脚本使用 32768 阈值和 5 倍容量比，开启混合驻留及逐层预取。下表给出源码默认值，
均放在 `--additional-config` 的 `kvaf_config` 中。现有 `kv_connector_extra_config`
继续控制 P→D 传输和 Decode Batch。

| D 配置 | 默认值 | 生效行为 |
| --- | --- | --- |
| `resident_threshold` | `0` | 正数启用 Target 共用 HBM 页池。按输入加目标输出选择整段驻留或 Hot/ABC 加 DDR 路径。 |
| `logical_history_to_target_ratio` | 驻留启用时为 `5` | 规划 Target 和 Index/MTP 的 HBM 预算，启用时使用自动 HBM profiling。 |
| `startup_reserve_mib` | 按原有策略 | 每卡为捕图及后续初始化留出的额外余量，单位 MiB，取非负整数。混部和当前 D 捕图路径默认 4096。旧版固定槽位 PD 路径省略该项时沿用原策略。Eager 或关闭捕图时不扣这笔余量。 |
| `profile_runtime` | `false` | 在自动显存分析期间建立正式 KVAF 会话，预热 Put/Get 通信资源并复用。开启时使用固定的传输后端，如 `aiv_direct`，不支持 `auto`。 |
| `hbm_group_size` | `1` | `1` 保持逐层布局，`4` 按模型原生 TopK 共享边界交错存放 D 侧 Target 的 Hot、ABC 和回放暂存区。 |
| `hot_tokens` | `8192` | 每请求每层的历史热槽数，不含 ABC。启用共享页池后可按 HBM 组指定数组。 |
| `transport_backend` | 省略时为 AIV Direct | 主层 Get 后端。设为 `auto` 时按抓图批大小选择。 |
| `autotune_backends` | 省略时使用当前路径全部候选 | 例如 `["aiv_direct", "aiv_gather"]`。显式数组必须非空且去重。 |
| `decode_backend` | `batch_get` | D 端设置 `li_fetch` 时，计算 TopK 的 Target 层使用 LIFetchV2。 |
| `enable_miss_stats` | `false` | D 端开启 LIFetchV2 历史 KV Miss 统计。BatchGet 沿用原有统计。 |
| `decode_prefetch_next_layer` | `false` | 复用逻辑 TopK 并用独立 AICPU GatherRead Stream 预取后续层，消费前等待设备 Event。 |

**调整每卡启动余量**

两项配置均用于自动显存分析，不能与手工指定 KV Cache 字节预算同时使用。PD 分离只改 D 的
`scripts/d_start.sh`，混部使用 `scripts/start_vllm_server.sh` 中的 `kvaf_startup_reserve_mib`
和 `kvaf_profile_runtime`。开启预热前请启动 K 服务，并使用提供 `NpuRuntime.warmup` 的配套 SDK。

1. 保持传输后端、最大序列长度、批次和捕图配置相同，先记录 4096 MiB、预热关闭的基线。
2. 仅开启 `profile_runtime`，确认每个 Worker 打印 `KVAF Runtime prepared during HBM profiling`。
   正式会话的分配已包含在原有 Torch 峰值和非 Torch 增量中。最终 HBM 注册、图捕获和依赖输出地址的资源仍在分析后分配。
3. 保留预热，先将 `startup_reserve_mib` 调到 2048。比较各卡 `KVAF HBM budget before pool split`、
   `KVAF HBM split` 和 `phase=ready`，再检查长序列并发压测时的显存峰值、抢占次数和 TPOT。
   余量充足时再测试 1024。设为 0 会取消这笔额外预留，仍有启动或运行时 OOM 风险。

对于同一组实测内存开销，从 4096 调到 2048 会给每卡物理 KV 预算增加 2 GiB。
共享池由容量比决定 Target 与 Index/MTP 各自增加的页数，还要扣除布局对齐余量。
应以日志中的实际页数和 Block 数评估并发，不能直接使用逻辑调度预算或设备空闲显存推算。

在 D 的 `kvaf_config` 中添加 `"hbm_group_size": 4` 即可单独测试四层交错，保持 `decode_backend="batch_get"`。
每个完整组内按 `逻辑槽位 × 4 + 组内层号` 寻址。不足四层的部分保持逐层布局，整个模型没有完整组时启动报错。
单独启用交错布局时，PD 接收区和 K 端 DDR 仍逐层注册，Block 地址计算、Indexer、MTP 和传输协议保持不变。
后台 Put 从交错区按层提取已确认的页，保持 `physical_group_size=1` 和原有 Put 窗口。该选项不启用 Packed Put 或逐层预取。
启用回放优化时，交错布局按请求提取预填充上下文。建议对照逐层布局实测 TPOT、TTFT 和 TPS。

已有可用的 PD BatchGet 环境时，单独切换布局无需重编 SDK。重启 D 后再启动 P 重新注册。
D 的 `server.log` 中搜索 `KVAF resident layout`，确认 `DDR_width_counts` 仅有宽度 1，`HBM_width_counts` 包含宽度 4。
示例组应显示 `HBM_layer_offsets=(0, 1, 2, 3)`，同层相邻 token 的间距为 2624 字节。

首次启用变长驻留、逐层预取或 LIFetchV2 时，在 D 容器构建配套的 SDK 和 KVIP。使用独立 SDK 构建目录，
以便同一服务器上的其他实例复用原产物。

```bash
KVAF_PD_SDK_ROOT=/path/to/PD-KVAF \
KVAF_PD_KVIP_ROOT=/path/to/KVIP-release \
bash scripts/build_kvaf_pd_a.sh --full --with-decode-kernels
```

### 使用本地 KVAF-Develop 和 KVAF-KVIP 构建

框架同级已有 `KVAF-Develop`、`KVAF-KVIP` 时，可用以下命令测试本地组合。
`--use-local-sources` 直接使用指定目录的源码，跳过固定 SHA 检查和旧版兼容补丁的
自动应用。KVAF 源码须已包含所需的 PD 兼容改动，KVIP 源码须提供支持驻留行的 LIDU。
此模式适合验证本地组合，正式复现仍可使用上面的锁定版本命令。

```bash
(
  set -euo pipefail
  base=/home/c00612283/kvaf_vllm_ascend
  cd "$base/vllm-ascend-v0.30.0rc2"

  export KVAF_PD_SDK_ROOT="$base/KVAF-Develop"
  export KVAF_PD_KVIP_ROOT="$base/KVAF-KVIP"
  export KVAF_PD_PYTHON=/usr/local/python3.12.13/bin/python3
  export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.0

  git log -1 --oneline
  git -C "$KVAF_PD_SDK_ROOT" log -1 --oneline
  git -C "$KVAF_PD_KVIP_ROOT" log -1 --oneline
  log="$base/pd-decode-build-$(date +%Y%m%d_%H%M%S).log"
  bash scripts/build_kvaf_pd_a.sh --full --with-decode-kernels --use-local-sources \
    2>&1 | tee "$log"
)
```

构建仍验证 SDK 绑定和 raw READ 产物。看到 `PD_SOURCE_INSTALL_OK` 后，用末尾打印的
`KVAF_PD_BUILD_DIR` 和 `KVAF_PD_KVIP_ROOT` 两行替换 D 启动脚本中加载 `env-d.sh` 的整行。
上面的目录布局对应以下设置。

```bash
export KVAF_PD_BUILD_DIR=/home/c00612283/kvaf_vllm_ascend/KVAF-Develop/build-npu
export KVAF_PD_KVIP_ROOT=/home/c00612283/kvaf_vllm_ascend/KVAF-KVIP
```

如果锁定版本构建报 `unable to read tree`，先检查固定提交是否仍在可用的 Git
历史中。可从之前成功构建的仓库或 Git bundle 恢复该提交，再用干净 checkout
构建。若已经编译成功但 D 报 `PD resident pages require the resident-row LIDU`，
先检查 D 是否加载了同次构建的 KVIP，再用 D 的 `/health` 和短请求验收。

K 服务使用匹配 PD KVAF 版本的产物。按需把 D 的 `resident_threshold` 设成 `32768` 或把
`decode_prefetch_next_layer` 设成 `true`。共享页池关闭时将 `resident_threshold`
和 `logical_history_to_target_ratio` 同时设为 `0`。

### D 端主层传输和输入准备

`scripts/d_start.sh` 的 `kvaf_config` 使用 `decode_backend="li_fetch"` 和 `transport_backend="aiv_direct"`。
如需对照 BatchGet，改为 `decode_backend="batch_get"` 并移除 D 的 `optimize_pd_recovery_get`，
关闭 `enable_miss_stats`。在 BatchGet 模式下可以用 `transport_backend="auto"` 搭配
`autotune_backends=["aiv_direct", "aicpu_gather"]`。以下示例开启融合取数路径的自动调优。

```json
{
  "decode_backend": "li_fetch",
  "transport_backend": "auto",
  "autotune_backends": ["aiv_direct", "aiv_gather"]
}
```

- `li_fetch` 的主层支持 `aiv_direct`、`aiv_gather`。固定某个后端时，将
  `transport_backend` 改为对应名称并省略 `autotune_backends`。
- `batch_get` 的主层还支持 `ubmem_direct`、`aicpu_gather`、`aicpu_scatter`、
  `aiv_scatter` 和 `aiv_gather_scatter`。按已安装的设备包、网络和 K 端服务选择候选。
  此配置只选 D 端主层 Get，P 端 Push、CPU Pull 和 DDR 发布沿用各自的配置。
- 旧字段 `batch_get_backend` 仅用于 BatchGet，与 `transport_backend` 互斥。
  `aiv`、`gather_read` 等旧名见 [混布通信后端说明](../scripts/README.md#decode-通信后端)。
  旧字段搭配 `li_fetch` 保持 Direct。新配置请按上述示例同时更新字段和候选。
- D 的 `kv_connector_extra_config` 已设置 `"optimize_pd_decode_pipeline": true`，用于重叠输入准备与 DP 通信。
  多 DP 的稳态纯 Decode 在 `li_fetch` 模式下可以提前发起 Target 的跨卡协调，
  同时准备本地输入。首 Token 提示回放、含 Prefill 的批次及不支持的执行模式沿用原路径。
  切换后对比相同请求下的主线程下发间隔、Target 首层到达差和 TPOT，关闭该项并重启 D 可回退。

`hot_tokens` 填整数时所有组共用一个容量。使用数组时，先设置正数 `resident_threshold`，
再按模型顺序为每个 HBM 组提供一个值。每个值至少 8192 且为 128 的整数倍。
数组模式要求 HBM 各组的主层（owner）与实际 Index-Share 组的主层逐层对应。
分组边界与数组长度都会校验。每层独立取 TopK 时，`hbm_group_size=1` 可以逐层填写。
采用共享 TopK 时按如下方式配置。

- `li_fetch` 根据模型的 `skip_topk` 自动绑定共享组。有四层共享组时使用 `hbm_group_size=4`，
  逐层 HBM 布局与共享组不匹配时无法使用数组。若需保留逐层布局，可将 `hot_tokens` 设成整数。
- `batch_get` 在 `hbm_group_size=4` 下使用数组，还需设置 `decode_index_share_group_size=4`。
  启用 `decode_prefetch_next_layer` 后会自动设置该共享组大小。
- HBM 的完整四层组共用一个值，不足四层的部分按单层计。仅相同宽度的组可共享页预算。
  例如一个四层共享组后接两个独立层，可配置 `"hot_tokens": [16384, 8192, 11264]`。

PD 的 DDR 仍为逐层布局，保持 `physical_group_size=1` 和 `dual_runtime=false`。

#### 根据采集流量离线尝试分组热槽

把同一模型、同一采集窗口的 D 侧 `kvaf_traffic_*.json` 放在同一目录，每个 Worker
仅保留一份。按现场值填写当前 `hot_tokens`（整数或带引号的 JSON 数组）、
`resident_threshold` 和 `hbm_group_size`。以下示例允许把单组上限从 16384 提高到 20480。

```bash
python3 scripts/summarize_kvaf_bandwidth.py ./d_decode_profile \
  --suggest-hot-tokens 16384 --resident-threshold 65536 \
  --hbm-group-size 4 --max-hot-tokens 20480
```

工具只打印候选数组，按每组每帧实际读取的 KV 行数估算需求。仅在同宽组间调剂，
每轮最多转出供给组的 1/8，保留 128 对齐、每组至少 8192 和原有分组总页数。
未传 `--max-hot-tokens` 时以当前最大值为限，等额配置可能没有可调空间。
峰值上升可能增加工作区和 HBM 占用。先核对启动容量，再对比相同负载下的
Miss 率、读取流量和 TPOT。原始采集文件不含模型标识，需按模型分目录。

### D 端对齐请求的首 Token 回放

在使用 NPU Push 的部署中，仅在 D 的 `kv_connector_extra_config` 中加入
`"optimize_replay_tail_push": true`。默认关闭，要求 `npu_hbm_push=true`。
请求级和分层传输都可使用，支持与 `optimize_pd_recovery_get` 并用。

启用或回退时，先排空请求并停止 P，重启 D 并等待就绪，再按原版本和配置启动 P。
D 重启后会生成新的连接身份，P 需要重新注册。K 服务和 SDK 无需更新。
启用后检查 D 启动日志中的 `KVAF PD optimize_replay_tail_push=True`。
回退时将开关设为 `false`，按相同顺序重启。

对于长度为 128 的整数倍且需要卸载的非空提示，P 的主 KV 贡献者在传输最后一个完整块时，
将该块的前 127 个 token 一并写入 D 现有的尾页接收槽。CPU Pull 仍将整个块写入 K。
D 确认各层写入和 DDR 目录发布完成后，首次回放最后一个 token 时直接从接收槽填充 ABC，
省去这 127 行的同步恢复读取。每个 Target 层增加 83,312 字节的 P 到 D 传输，
没有索引数据需要发送的层也会新增一次 HBM 写入。正常 Decode 仍按需访问历史 KV。

非对齐、全驻留和被 `verify_kv` 选中校验的请求沿用原路径。回放位置变化时仍按原策略恢复。
如接收槽归属变化或缺少某层的写入确认，D 会阻止发布该请求的 KV。

验证时以分词后的实际长度为准。例如 98,304 个 token 的卸载请求可命中，130,012 个 token
的请求不会命中。每个 D Worker 首次在第 0 层提交回放前缀拷贝时打印一次
`KVAF PD replay tail HBM import submitted`，其中 `prefix_tokens=127`。
该记录只表示拷贝已提交，仍需检查请求完成情况。

### D 端 LIFetchV2

`scripts/d_start.sh` 已设置 `"decode_backend": "li_fetch"`。P 和 K 配置保持不变。D 使用
URMA、逐层 DDR 和原有 Put 窗口，支持 `hbm_group_size=1` 或 `4`。可单独开关 `decode_prefetch_next_layer`。

- 适用于 TopK 2048、32 个索引头、128 token 页、FP8 主 KV 和 FP8 索引 KV（FP32 scale）。
  D 使用 MTP2 或 MTP3，`max_num_seqs` 不超过 32，`jettys_per_core=2`。
  `max_model_len` 不超过 1048576，`hot_tokens` 为 8192 到 65536 之间的 128 倍数。
- Decode 中计算 TopK 的层由 LIFetchV2 融合索引选择和取数。共享 TopK 的后续层复用取数计划，
  使用各自的 DDR 地址表执行 Get。开启逐层预取时，后续层可沿用 GatherRead。
  `transport_backend` 控制主层 Get，逐层预取仍独立选择 AICPU GatherRead。
- 固定版本构建时，KVIP 按设备型号在 `$KVAF_PD_KVIP_ROOT/build/lifetch` 下缓存算子。
  请保留 KVAF 源码头文件、CMakeCache.txt、CANN 编译环境和该目录的写权限。

如需将 D 的恢复读取与 LIFetchV2 的 AIV Direct 执行队列分开，在 D 的
`kv_connector_extra_config` 中加入 `"optimize_pd_recovery_get": true`。
该开关默认关闭，仅支持 `kvaf_config.decode_backend="li_fetch"`，不需要修改 P。

- 开启后，首 Token 回放时需要从 DDR 补齐的历史 KV、驻留区初始化和本地重算的
  Prefill 历史读取使用 AICPU GatherRead。已直接写到 D 的短序列仍跳过重复读取。
  长序列的 CPU Pull、常规 Decode、MTP、Put 和诊断校验沿用原路径。
- 恢复读取复用原有 D 到 K 的 DDR 会话。已开启下一层预取时共用一条 GatherRead 流，
  未开启预取时在初始化阶段增加一条固定流和相应通信资源。两种模式都需要配套的
  KVAF SDK 和支持 GatherRead 的 K 端服务。初始化或传输失败会报错，不自动切回 AIV。
- 重启 D 后可查找 `KVAF PD optimize_pd_recovery_get=True recovery_backend=gather_read`。
  关闭开关并重启 D 可恢复原有 AIV Direct 读取。该开关不重试失败请求，也不重建故障连接。

`scripts/d_start.sh` 在 `kvaf_config` 中默认关闭 Miss 统计。设置 `"enable_miss_stats": true` 并重启 D，启动日志应出现
`KVAF LIFetchV2 enable_miss_stats=True`。开启后每轮反馈额外异步回传一次索引组计数表。
各 Worker 在持续 Decode 时约每 5 秒输出一条 `KVAF hot miss summary`。

- `overall_miss_pct = 100 × misses / references`。每个请求每轮按索引组统计去重后的历史 KV，
  分子和分母均按共享的物理层数加权。跨 Worker 汇总时先分别累加分子和分母。
- MTP 重复访问只计一次，排除 ABC 尾部、图填充和短序列全驻留行。没有有效历史访问时
  可能只输出 `KVAF Get summary`，此时没有可计算的 Miss 率。
- `request_round_miss_pct` 按请求和轮次统计分布。`get_tokens_4layer` 等字段按索引组统计取数量。

如果 D 已有能跑 BatchGet 的本地 `build-npu` 和配套 KVIP，可停掉使用该 SDK 的实例后，
在 D 容器的框架根目录增量编译并启动。以下示例使用框架同级的 `KVAF`、`KVIP` 和自定义 D 启动脚本。

```bash
KVAF_PD_SDK_ROOT="$PWD/../KVAF" \
KVAF_PD_KVIP_ROOT="$PWD/../KVIP" \
bash scripts/build_kvaf_pd_a.sh --sdk-only --use-local-sources --with-lifetch \
  --start-d ../d_k4_dp8tp1start.sh
```

- 固定版本的 SDK 已有图资源绑定、租约转发和 `kvaf_batch_get_device.h`。
  `--with-lifetch` 的增量构建会更新 SDK Python 绑定并检查 KVIP 算子，保留 AICPU 包。
  使用旧版本地源码时，脚本仅在接口缺失且有对应补丁时准备兼容接口，
  将回退补丁保存在 `build-npu/lifetch-applied.*.patch`。
- 首次完整安装时，在上文的 `--full --with-decode-kernels` 命令后追加 `--with-lifetch` 可额外验证绑定。
  构建前检查 KVIP 的 `GATHER_FETCH_AIVS`、`FetchWorkspace`、`fetch_backend` 和 Gather 租约接口，
  构建后检查 KVAF 的 `get_execution_resources` 和图资源绑定。若旧版只有 Direct 接口，
  请先切换到版本表中的配套源码，再重新构建。
- 省略 `--start-d` 只编译和检查。传入启动脚本时，检查通过会打印 `LIFETCH_V2_BINDING_OK` 并启动 D。
  脚本支持单处 `kvaf_decode_backend=batch_get` 或单独一行的 JSON 字段 `"decode_backend": "batch_get"`，
  在同目录生成 `*_lifetch.sh` 并仅切换此项。已有不同内容的副本会保留并中止启动。
  已设置 `li_fetch` 时直接使用原脚本。脚本内写死的 SDK 和 KVIP 路径须与构建目录一致。

### D 端 GatherRead 进度超时

固定 SDK 已包含按进度计时的 GatherRead。首次安装使用 `--with-decode-kernels`，
可追加 `--with-gather-deadline` 核对源码和已安装包，不需要旧版补丁。

旧版本地组合 KVAF `e10e16b3` 和 KVIP `f47025e` 仍可单独使用
`--use-local-sources --with-gather-deadline` 补齐超时逻辑。该组合不适用于新版 `--with-lifetch`。
脚本仅对缺失该逻辑的旧源码应用 `kvaf-gather-progress-deadline.patch` 中的 `gather_read.cc` 变更。
补丁缺失、源码不兼容或安装检查失败时停止，不启动 D。
进度超时只涉及 AICPU GatherRead，无法修复 K 服务进程的段错误。

先排空请求并停止 P、D。安装会更新当前 CANN 的共享 AICPU 包，确认同环境其他实例也已停用。
在 D 容器的框架根目录执行，以下两个命令按环境二选一。

```bash
export KVAF_PD_SDK_ROOT="$(realpath ../KVAF)"
export KVAF_PD_KVIP_ROOT="$(realpath ../KVIP)"
export KVAF_PD_BUILD_JOBS=4

# 已有支持 AICPU 的 build-npu，只更新设备包，沿用当前 Decode 后端。
bash scripts/build_kvaf_pd_a.sh --sdk-only --use-local-sources --with-gather-deadline

# 首次部署本地源码，同时构建框架、SDK、LIDU 及 LIFetchV2 依赖。
bash scripts/build_kvaf_pd_a.sh --full --use-local-sources --with-decode-kernels \
  --with-lifetch --with-gather-deadline
```

增量命令加 `--with-lifetch` 可同时更新 Python 绑定。两种命令均可追加
`--start-d ../d_k4_dp8tp1start.sh`。只有显式传入 `--with-lifetch` 才会切换启动脚本的
Decode 后端。脚本用 SDK 安装器比对构建包、配置和 CANN 已安装文件，看到
`GATHER_PROGRESS_DEADLINE_OK` 后启动 D，再启动相同 SDK 版本的 P 重新注册。仅更新 D 的设备包时，P、K 无需重编。

替换已有完整安装时，脚本将旧包和配置保存到 `build-npu/gather-backup.*` 并打印恢复命令。
回退前停用相关进程，按日志中的命令恢复设备包。若本次应用了源码补丁，按对应的
`git apply -R` 提示还原源码后再构建。省略开关不会撤销已应用的补丁。

### 手动核对 LIFetchV2 依赖

也可在 D 容器用启动脚本相同的环境变量手动检查已安装的依赖。

```bash
(
  set -eo pipefail
  source "$KVAF_PD_KVIP_ROOT/scripts/env.sh"
  export PYTHONPATH="$KVAF_PD_BUILD_DIR/python${PYTHONPATH:+:$PYTHONPATH}"
  "${KVAF_PD_PYTHON:-python3}" - "$KVAF_PD_BUILD_DIR" <<'PY'
import sys
import kvaf
from kvip.adapters.vllm.lifetch_v2 import V2Workspace, bind_v2_selectors
from kvip.runtime.build import kvaf_build_paths

if not callable(getattr(kvaf.NpuRuntime, "get_graph_urma_resources", None)):
    raise SystemExit("KVAF SDK 缺少 get_graph_urma_resources")
print(kvaf.__file__, kvaf_build_paths(sys.argv[1]))
PY
)
```

先启动 D，再启动 P 重新注册。D 的每个 Worker 成功绑定时会打印 `KVAF decode backend=LIFetchV2 transport=urma`。
在实际 Decode 请求的 NPU profiler 中检查 V2 算子。需要回退时将 D 的 `decode_backend` 改回 `batch_get` 并按相同顺序重启。

变长压测沿用 [HTTP benchmark](../scripts/README_benchmark.md#变长序列)。
用固定 `plan.jsonl` 对照两个服务，记录各长度桶的 TTFT 和 TPOT，再比较有效重叠窗口中的 TPS。

## 6. 请求、验收和回滚

1. 普通 Proxy 模式先用 `smoke.sh` 发短请求，再用 `smoke.sh /path/to/prompt.txt` 发确定性长请求。同步模式用 `benchmark.py --levels 1` 验证每个 D Rank 的首步 batch。建议长输入跨越 128 token block 和 P 的 8192 token 调度分段，输入和输出总长控制在 `133120` 以内。
2. D 核对八个 `KVAF CPU route`，P 核对多 MR 注册，K 核对对应端口的探测与 Pull 日志。字节验收时可在两端启动脚本同时改为 `diagnostics_requests=1`、`verify_kv=true`，再运行 `python3 scripts/check_kvaf_pd_diagnostics.py --require-ddr --require-compute P日志 D日志`。测性能前恢复默认值。
3. 默认的 `--max-num-seqs` 为 P 侧 32、D 侧 16。压测前核对 K 的 NUMA 可用 DDR 和 D 的 Indexer/MTP HBM。用现有 benchmark 逐级验证实际 D batch、TTFT、TPOT 和 TPS。需要整组 KV 就绪后再 Decode 时，在 Proxy 侧设置 `enabled: true`，使用能够读取运行中 D 容量的同版 Proxy 和 benchmark。 [同步 Decode 使用说明](kvaf_pd_performance_tool/DECODE_BATCH.md)
4. 日志位于框架检出的 `pd-logs/{p,d,proxy}/时间_PID/server.log` 以及 K 宿主机的 `pd-pool-logs/{k1,k2,coordinator}/时间_PID/`。停止时先停新流量并排空，按 Proxy → P → D 停止，再处理本轮 K 服务和协调器。回滚恢复旧框架、SDK、K 二进制和启动配置，然后按本说明的启动顺序恢复。

脚本默认 P 用 MTP1，D 用 MTP3，block size 为 128。P 使用 TP0-only 传输，D 使用 URMA 和 `batch_get`。
D=4、5 所需的算子能力见 [MTP 配置](kvaf_pd_2nodes_configuration.md#3-图模式异步调度与-mtp)。更新构建路径或依赖版本后，按以上步骤重新验收。

### PD Benchmark 的 Decode TPS

每轮按 `levels × D DP size` 发起请求。客户端以最晚首 token 到达为起点，以最早末 token 到达为终点。仅统计 `(起点, 终点]` 内实际收到的 token 增量。同一个 SSE 事件里的多个 token 共用收包时间戳，按整组归入窗口。该窗口反映客户端观测，D 实际 batch 和 KV 释放时刻需要 D 侧证据。

`Decode TPS (Global/Avg)` 分别显示单轮的全局 TPS（窗口内 token 数除以窗口秒数）和按 D DP 数折算的平均 TPS。多轮全局 TPS 均值仍保存在 `result.json` 的 `decode_tps_by_level`。校验公式使用同窗口等效 TPOT（`overlap.tpot_ms`），即 `Global TPS × overlap.tpot_ms / 1000 = 总并发`。表格的请求 TPOT 分位数使用各请求自己的输出时间。

公共窗口时长小于等于零时，打印 `N/A/N/A` 和失败原因。若该档位没有有效轮次，`Valid Waves` 为 `0`。

## 脚本入口

- [PD 构建入口](../scripts/build_kvaf_pd.sh) · [P 侧 LMCache 参数与容量](#lmcache-参数与容量) · [TP1 模板](../scripts/lmcache_p.yaml) · [TP8 模板](../scripts/lmcache_p_tp.yaml)
- [A 容器安装](../scripts/build_kvaf_pd_a.sh)
- [K 宿主机编译](../examples/disaggregated_prefill_v1/kvaf_2a_2k/build_k.sh)
- [K1/K2 启动](../examples/disaggregated_prefill_v1/kvaf_2a_2k/k_start.sh) · [初始化协调器](../examples/disaggregated_prefill_v1/kvaf_2a_2k/coordinator_start.sh)
- [P 启动](../scripts/p_start.sh) · [D 启动](../scripts/d_start.sh)
- [Proxy 启动](../examples/disaggregated_prefill_v1/kvaf_2a_2k/proxy_start.sh) · [请求冒烟](../examples/disaggregated_prefill_v1/kvaf_2a_2k/smoke.sh)
