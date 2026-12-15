# KVAF PD 与 vLLM-DSA 合并版交接

2026-12-15 ｜ 集成分支 `feat/kvaf-pd-dsa-integration` ｜ 合并提交 `9f48adc7af4c023a370e32325df833960144a10d`

## 版本和范围

| 项目 | 分支 | 提交 |
| --- | --- | --- |
| 目标仓 vllm-ascend-v0.30.0rc2 | `v0.30.0rc2-develop` | `119ccec3c` |
| 来源仓 vLLM-DSA | `v0.30.0rc2` | `80f678e73` |
| 共同基线 | 两个父提交的最近共同祖先 | `7e23500bf` |

这版按指定分支重新做了三方合并，包含源分支相对共同基线的 48 个变更文件。合并后相对 PD 基线共变更 55 个文件。早期分析中提到的 `feat/kvaf-native-prefill` 属于另一条开发线，其 Native Prefill、APC 统计等独立提交未引入本版。

### 与开发分支的差异

推送本版时，远端 `v0.30.0rc2-develop` 已新增提交 `9d49fb2a1`，支持 D 端首 token 按 TopK 稀疏读取。本版基于 `119ccec3c`，未包含该提交。复测本版时请勿配置 `first_token_sparse_get`。

Git 试合并确认两个版本在 `vllm_ascend/distributed/kv_transfer/kvaf/` 下的 `cache_policy.py` 和 `pd/backend.py` 有冲突。后续合入开发分支时，需要分别验证全量回放和 TopK 稀疏读取，确保热槽只记录已实际读取的 KV。

## 获取代码

在目标仓内执行以下命令。分支包含代码合并提交和本交接文档，原开发分支保持不变。

```bash
git fetch origin feat/kvaf-pd-dsa-integration
git switch feat/kvaf-pd-dsa-integration
git log -1 --format="%H %P" 9f48adc7a
```

代码合并提交的第一父提交为 `119ccec3c`，第二父提交为 `80f678e73`。如需严格复现本次验证，可在工作区干净时执行 `git switch --detach 9f48adc7a`。

## 哪些优化会在 PD 生效

| 功能 | 合并后的行为 |
| --- | --- |
| CPU LRU、ABC 更新、热槽预热、RoPE 连续布局 | 迁入。CPU LRU 需 C++17 编译器，构建失败会回退到 KVIP SlotLRU。保留 PD 的逐轮反馈条件、分批统计和后台 Put 保护。 |
| D 端末 token 回放 | 直接用注意力读取的历史填充热槽。已接收的整页跳过空 Put，避免等待其他请求的后台写入。仍保留尾页恢复、暂存区边界检查和真实新页发布。 |
| 分层热槽 | D 默认仍为每层 8192。启用共享页池后可按 Target 层设置数组，要求独立 Index 组。调度器和 Worker 使用相同页预算。配置见[启动说明](../scripts/README.md#kvaf-pd-分离的配置差异)。 |
| Decode 下发与 DP 归约重叠 | 已迁入源码，触发条件包含多 DP 和 `li_fetch`。PD 继续使用 `batch_get`，因此这项重叠不会在默认 PD 路径触发。 |
| GLM-5.3 Hybrid SFA | 算子与绑定已合入，默认关闭，MTP 另有开关。原有 P/D 启动脚本未改。 |

## 验证结果

- 在 WSL Ubuntu、Python 3.12、PyTorch 2.10 CPU 和 KVIP `1ad360fc` 下，KVAF、KVIP、PD、启动及指标相关用例共 519 个通过，1 个要求 Ascend NPU 的页更新用例跳过。缺少 vLLM 和 torch_npu，使用 `--noconftest` 及 CPU 模拟，未完成完整 Model Runner 和 NPU 测试。
- 覆盖率抽测范围为 `vllm_ascend/distributed/kv_transfer/kvaf/` 下相对 PD 基线改动的 10 个 Python 文件，覆盖新增可执行行 773/812，约 95.2%。不含 C++、NPU 算子和整个插件。
- 35 个变更 Python 文件通过 Ruff 0.14.0 检查和格式检查。Git 差异检查及归档校验通过。`bash format.sh ci` 在安装 pre-commit 钩子环境时超时。
- 两层 CPU 模拟中，4097 token 回放每层在准备阶段的历史读取由合并初版的 4096 降为 0，注意力阶段仍读 4096。4096 token 回放每层准备阶段保留 127 个尾页 token，注意力阶段仍读 3968。对照是合并过程中的初版，数据表示读取量，不能据此推导线上时延收益。

## 真机复测

1. 固定模型、KVAF/KVIP 版本、硬件、TP/DP、MTP、图模式和负载，对照 `119ccec3c` 与 `9f48adc7a`。两版分别构建插件，使 Python 和原生算子版本匹配。先沿用相同的 `scripts/p_start.sh` 和 `scripts/d_start.sh`。
2. 输入覆盖 4096、4097 和长上下文，比较单请求、目标并发和新老请求混合三种负载。先核对输出、回放、Put 完成及请求回收，再统计 TTFT、首个 Decode 间隔、稳态 TPOT、P95 和吞吐。
3. 若时延仍高，分别看 P 端排队与计算、KV 交接、D 端回放和稳态 Decode。记录每层 Get、Put 等待、LRU 更新与 MTP 接受率。分层热槽和 Hybrid SFA 分开试验，每轮只变一个配置。
