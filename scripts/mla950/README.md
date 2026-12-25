# GLM MlaPrologV3 启动与对照

沿用 [GLM 整网环境](../README.md)，从仓库根目录运行。切换前先停掉上一轮服务。以下命令均支持原有的 `--kvip-root KVIP_CHECKOUT`。

| 启动方式 | 命令 |
| --- | --- |
| 默认使用原算子 | `bash scripts/start_vllm_server.sh` |
| 本次开启优化 | `bash scripts/start_vllm_server.sh --mla-prolog-v3-opt` |
| 本次强制使用原算子 | `bash scripts/start_vllm_server.sh --no-mla-prolog-v3-opt` |

[启动脚本](../start_vllm_server.sh)中的 `enable_mla_prolog_v3_opt` 默认为 `false`。关闭时跳过编译、预检和优化库加载，即使已有缓存也直接调用 `torch_npu.npu_mla_prolog_v3`。命令行开关仅影响当次启动。

## PD 分离时启用 D 侧优化

[D 启动脚本](../d_start.sh)沿用 [PD 构建环境](../../docs/kvaf_pd_2Anodes_2Knodes_configuration.md)，从 `env-d.sh` 加载 KVIP 和 KVAF。只测 MLA 时，运行 `bash scripts/d_start.sh --mla-prolog-v3-opt`。若要同时测 SFA 输出投影权重预取，可在 D 节点运行以下命令。

```bash
VLLM_ASCEND_ENABLE_OPROJ_PREFETCH=1 VLLM_ASCEND_OPROJ_PREFETCH_MIB=30 \
  bash scripts/d_start.sh --mla-prolog-v3-opt
```

MLA 和 OProj 默认均关闭。可用 `--no-mla-prolog-v3-opt` 强制关闭本次 MLA 优化。D 使用与服务相同的 Python 编译并预检，成功后将 `enable_mla_prolog_v3_opt` 写入 `--additional-config` 顶层。`enable_mlapo` 保持原配置。OProj 由两个环境变量单独控制，默认预取上限为每层 30 MiB。调整后重启 D 以重新捕图，P 和 K 无需打开这些计算开关。

下面的整网测量命令适用于混部。PD 分离时将压测请求发送到 Proxy，另在 D 侧采集 profiling。用 `timing.py` 解析 D 的导出目录，检查各卡任务和回退。D 脚本默认每卡最多 12 条请求，MTP3 满批时通常为 48 行，具体以图补齐后的 T 为准。

## 如何确认生效

- 开启优化且使用 TP1、关闭 DSA CP 时，启动脚本在拉起各 DP 进程前检查逻辑卡 0。首次在兼容设备上自动编译并对照原算子，检验 eager、两次图回放的 Qn、Qr、Cq、尺度及整块 C8 写入，覆盖跨页、换槽和 `-1` 填充。通过后将库缓存在 `build/mla950/`，源码或运行时版本变化时重新验证。
- 服务日志出现 `MLA950 route=MlaPrologV3Opt T=16` 表示该行数命中了优化路径。预检通过只表示库可用。实际设备耗时和命中次数见下方对照测试。
- 28 核、编译或预检失败、准备超时（15 分钟）、库加载失败、形状或布局不匹配时使用原版。已发射的调用可能已写 KV，遇到执行异常时不重试同一批数据。

仅在 950DT 的 32 AIC / 64 AIV、MXFP8、C8 PA_BSND、64 个本地头、隐藏维 6144 下启用。T 为包含图补齐的输入行数，支持 4 到 128 的 4 的倍数。MM4 在 L1 保留同一头的 Qc，供四个输出列块复用。T 大于 64 时，MM3 在等待 Cq 归一化期间预取首片权重，并用两个 L1 槽保留分片后的 Cq。较小的 T 沿用原有 Cq 复用。

编译使用 CANN 9.2.1、bisheng、Git 和支持 C++20 的主机编译器。[内核头文件](../../csrc/mla950/vendor) 来自 [ops-transformer](https://gitcode.com/cann/ops-transformer) 的 `e3043016bd058787ef2fbf5ef4afbef5c6d9f0d0`，保留[上游许可](../../csrc/mla950/CANN-LICENSE.txt)。[复用补丁](../../csrc/mla950/reuse.patch) 仅应用于临时副本。无需联网、另拉仓库或修改系统 OPP。

## 整网对照

两轮使用相同模型、并行度和负载。启动脚本沿用 TP1 / DP8、KVAF、3 个 MTP 草稿 token 和每副本最多 24 个请求。满批校验时，16 个请求可对应 T=64，24 个请求可对应 T=96。两轮均传 `--batch 24` 可观察大批量 MM3，实际 T 以运行日志为准。单独解析 Profile 需要 Python 3.10+ 和 `regex`。

1. 按默认命令启动原版服务，就绪后在另一个终端采集基线。将 `--profile` 换成本轮服务打印的 `traces` 目录，每轮使用新的输出目录。

    ```bash
    python3 scripts/mla950/measure.py stock --profile /path/to/stock-traces --out scripts/result/stock
    ```

2. 停止服务，带上 `--mla-prolog-v3-opt` 重新启动，就绪后采集优化版。

    ```bash
    python3 scripts/mla950/measure.py opt --profile /path/to/opt-traces --out scripts/result/opt \
      --reference scripts/result/stock/tokens.json
    ```

`stock` 和 `opt` 仅用于核对实际设备任务。每个副本默认 16 条请求，输入 1024、输出 64，预热至少 8 个 token 后采集 32 个 token。脚本比较两轮每个请求的输入及贪心生成 token 指纹。若任一新导出缺少预期任务或 token 不一致，脚本以非零状态退出。混跑时按任务名分开统计。

| 文件 | 读数 |
| --- | --- |
| `summary.csv` | 各卡任务次数、均值、P50、P95 和总耗时，单位 µs |
| `samples.csv` | 每个设备任务的起点、耗时和来源 |
| `benchmark/result.json` | 非采集轮的整网 TPOT 与 TPS。使用旧版 benchmark 时也兼容唯一的 `benchmark/*/result.json` |

可用 `python3 scripts/mla950/timing.py /path/to/trace.json --out scripts/result/parsed --require opt` 单独检查已有导出。该命令只要求至少命中一次。
