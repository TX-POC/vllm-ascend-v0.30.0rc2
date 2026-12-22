# GLM53 vs QSFA MTP=3 性能对比分析

> 日期：2026-12-11  
> 范围：端到端 A/B + msprof 算子统计 + 单算子 prefill / MTP decode 对比  
> 对比对象：QSFA baseline vs GLM53 Hybrid  
> 主要数据来源：
>
> - `/tmp/run_mtp3_qsfa_vs_glm53_full.log`
> - `/tmp/MTP3_E2E_MULTI/*.log`
> - `/tmp/run_mtp3_msprof_multi_full.log`
> - `/tmp/PROF_GLM_RETRY/.../op_statistic_*.csv`
> - `/tmp/MTP3_MSPROF_MULTI/qsfa/.../op_statistic_*.csv`
> - `/tmp/qsfa_vs_glm53_prefill_singleop.log`
> - `/tmp/qsfa_vs_glm53_mtp_singleop.log`

---

## 1. 最终结论

当前正式口径由三部分组成：

### 1.1 端到端

```text
GLM53 端到端输出吞吐约为 QSFA 的 1.07x
GLM53 生成阶段耗时约降低 6.5%
```

### 1.2 msprof 算子统计

```text
GLM53 attention 总 device 时间约为 QSFA 的 46%
GLM53 attention 平均单次耗时约为 QSFA 的 69%
GLM53 attention device time ratio: 1.678%
QSFA  attention device time ratio: 2.699%
```

### 1.3 单算子 prefill / MTP decode

```text
prefill 单算子:
  GLM53 约 1.40x ~ 1.42x faster than QSFA

MTP=3 decode/verify 单算子:
  整体速度比中位数约 1.30x
  范围约 1.02x ~ 1.42x
  128K KV 场景稳定在 1.35x ~ 1.42x
```

综合判断：

```text
GLM53 attention kernel 本身明显优于 QSFA；
但 attention 在当前端到端整网中的占比只有约 1.7%~2.7%，
因此 kernel 级 30%~40% 的优势，在端到端上被摊薄为约 7%。
```

---

## 2. 端到端 A/B 配置

多 prompt / 固定长度 A/B 使用：

```text
VLLM_NUM_PROMPTS=16
VLLM_MAX_TOKENS=128
VLLM_MAX_NUM_SEQS=16
VLLM_IGNORE_EOS=1
VLLM_TEMPERATURE=0
VLLM_SEED=0
VLLM_NUM_SPECULATIVE_TOKENS=3
VLLM_MTP_METHOD=deepseek_mtp
```

运行顺序：

```text
QSFA run1
GLM53 run1
GLM53 run2
QSFA run2
```

环境变量切换：

```text
QSFA:
  VLLM_ASCEND_ENABLE_GLM53_HYBRID unset
  VLLM_ASCEND_GLM53_ALLOW_MTP unset

GLM53:
  VLLM_ASCEND_ENABLE_GLM53_HYBRID=1
  VLLM_ASCEND_GLM53_ALLOW_MTP=1
```

固定长度生成已确认：

```text
prompts=16
max_tokens=128
generated_tokens=2048
min_output_tokens=128
max_output_tokens=128
```

即：

```text
16 * 128 = 2048
```

两侧生成 token 数完全一致。

---

## 3. 多 prompt 端到端结果

### 3.1 `output toks/s`

| Backend | Run1 | Run2 | Average |
|---|---:|---:|---:|
| QSFA | 175.8841 | 181.8305 | 178.8573 |
| GLM53 | 184.1166 | 198.7584 | 191.4375 |

计算：

```text
speedup = 191.4375 / 178.8573 ≈ 1.070
```

即：

```text
GLM53 端到端输出吞吐提升约 +7.0%
```

### 3.2 `elapsed_time`

| Backend | Run1 | Run2 | Average |
|---|---:|---:|---:|
| QSFA | 11.644032 s | 11.263236 s | 11.453634 s |
| GLM53 | 11.123385 s | 10.303965 s | 10.713675 s |

生成阶段耗时降低：

```text
1 - 10.713675 / 11.453634 ≈ 6.5%
```

### 3.3 `requests/s`

| Backend | Run1 | Run2 | Average |
|---|---:|---:|---:|
| QSFA | 1.3741 | 1.4206 | 1.39735 |
| GLM53 | 1.4384 | 1.5528 | 1.49560 |

提升：

```text
1.49560 / 1.39735 ≈ 1.070
```

同样约：

```text
+7.0%
```

### 3.4 稳定性

QSFA 两次：

```text
175.8841 / 181.8305 toks/s
差异约 3.3%
```

GLM53 两次：

```text
184.1166 / 198.7584 toks/s
差异约 7.7%
```

两次 GLM53 都高于两次 QSFA，因此方向为正，但 `+7%` 不应被解释为非常精确的稳定提升值。

---

## 4. wall_seconds 不作为性能结论

`wall_seconds` 包含：

```text
进程启动
模型加载
EngineCore 初始化
generate
shutdown
```

模型加载时间约：

```text
QSFA run1:  66.15 s
GLM53 run1: 57.86 s
GLM53 run2: 65.10 s
QSFA run2:  64.59 s
```

生成阶段耗时约 10~12 秒，远小于模型加载。

因此：

```text
正式比较必须使用 E2E_SUMMARY.elapsed_time / output_tokens/s，
不要使用 wall_seconds。
```

---

## 5. msprof 算子级对比

### 5.1 分支确认

QSFA profile：

```text
无 Glm53HybridSparseMla
有 KvQuantSparseFlashAttention
```

GLM53 profile：

```text
有 Glm53HybridSparseMla
```

说明 QSFA / GLM53 两条路径确实分别生效。

### 5.2 第一次 GLM53 msprof 异常说明

第一次 GLM53 msprof 没有生成 `op_statistic.csv`，原因是显存不足：

```text
ValueError: Free memory on device (21.87/91.75 GiB)
less than desired GPU memory utilization (0.9, 82.58 GiB)
```

清理残留进程后单独重跑 GLM53 profile，结果有效。

### 5.3 attention 算子统计

| Backend | Attention OP | Count | Total Time(us) | Avg Time(us) | Ratio(%) |
|---|---|---:|---:|---:|---:|
| QSFA | `KvQuantSparseFlashAttention` | 6561 | 123022.042 | 18.751 | 2.699 |
| GLM53 | `Glm53HybridSparseMla` | 4374 | 56957.515 | 13.022 | 1.678 |

GLM53 额外统计：

```text
Min Time = 6.493 us
Max Time = 20.804 us
```

### 5.4 总耗时与单次耗时

```text
QSFA  attention total = 123022.042 us ≈ 123.02 ms
GLM53 attention total =  56957.515 us ≈  56.96 ms
```

降低：

```text
1 - 56.96 / 123.02 ≈ 53.7%
```

单次平均：

```text
QSFA  avg = 18.751 us
GLM53 avg = 13.022 us
```

降低：

```text
1 - 13.022 / 18.751 ≈ 30.6%
```

### 5.5 device 时间占比

```text
QSFA  attention Ratio = 2.699%
GLM53 attention Ratio = 1.678%
```

相对降低：

```text
1 - 1.678 / 2.699 ≈ 37.8%
```

### 5.6 调用次数差异

```text
QSFA  Count = 6561
GLM53 Count = 4374
```

GLM53 调用次数减少约：

```text
1 - 4374 / 6561 ≈ 33.3%
```

所以 msprof 中 attention 总时间下降来自两部分：

```text
1. 单次 attention 更快：18.751 us -> 13.022 us
2. attention 调用次数更少：6561 -> 4374
```

不能把 attention 总耗时下降全部归因于 kernel 单次执行更快。

---

## 6. 单算子 prefill 性能对比

### 6.1 配置

脚本：

```text
bench_qsfa_vs_glm53_singleop.py
```

模式：

```text
--mode prefill
```

配置：

```text
seq_lens    = 65536, 131072
prompt_lens = 4096, 8192, 12288
batch       = 1
chunk_sizes = 4096, 8192, 12288, 0
topk        = 2048
index_mode  = randint
```

其中：

```text
0 = 不切 chunk
```

### 6.2 `no_chunk` 代表结果

| seq_len | prompt_len | GLM53 median(us) | QSFA median(us) | GLM53 speedup |
|---:|---:|---:|---:|---:|
| 65536 | 4096 | 5101.376 | 7161.832 | 1.404x |
| 65536 | 8192 | 10174.696 | 14311.090 | 1.406x |
| 65536 | 12288 | 15282.453 | 21630.790 | 1.415x |
| 131072 | 4096 | 5106.581 | 7205.233 | 1.411x |
| 131072 | 8192 | 10176.059 | 14409.879 | 1.416x |
| 131072 | 12288 | 15299.539 | 21594.364 | 1.411x |

统一结论：

```text
prefill 单算子 GLM53 约 1.40x ~ 1.42x faster than QSFA
median 延迟降低约 29%
q_rows/s 提升约 40%
```

### 6.3 chunk 粒度影响

同一 `prompt_len` 下：

```text
chunk_size = 4096 / 8192 / 12288 / no_chunk
```

结果几乎一致，差异基本小于：

```text
0.5%
```

说明：

```text
在单算子 benchmark 中，把 prefill 切成 4K/8K/12K chunk，
对 attention kernel 总执行时间几乎没有影响。
```

该结论只覆盖 kernel 层，不覆盖框架调度、KV 写入、prefill/decode overlap。

### 6.4 seq_len 影响

64K 与 128K 差异很小：

```text
prompt_len=4096:
  65536  GLM53 ≈ 5101 us
  131072 GLM53 ≈ 5106 us
```

原因：

```text
topk 固定 2048
每个 query row 的有效 KV 访问量固定
seq_len 主要改变 KV cache 大小和 index 取值范围
```

### 6.5 prompt_len 扩展

```text
GLM53:
  4096  -> ~5.1 ms
  8192  -> ~10.2 ms
  12288 -> ~15.3 ms

QSFA:
  4096  -> ~7.15 ms
  8192  -> ~14.3 ms
  12288 -> ~21.6 ms
```

基本线性扩展，`q_rows/s` 稳定：

```text
GLM53 ≈ 800k ~ 807k q_rows/s
QSFA  ≈ 568k ~ 573k q_rows/s
```

---

## 7. 单算子 MTP=3 decode/verify 性能对比

### 7.1 配置

模式：

```text
--mode mtp
```

配置：

```text
seq_lens   = 131072, 49152, 16384
requests   = 128, 64, 40, 32, 20, 16
q_rows     = requests * 4
topk       = 2048
index_mode = randint
```

含义：

```text
每个请求展开为 4 行 query
模拟 MTP=3 的 1 主 token + 3 speculative token verify 形态
```

### 7.2 speedup 汇总

表中为：

```text
speedup = QSFA median_us / GLM53 median_us
```

| seq_len | req=128 | req=64 | req=40 | req=32 | req=20 | req=16 |
|---:|---:|---:|---:|---:|---:|---:|
| 131072 | 1.42x | 1.40x | 1.34x | 1.37x | 1.35x | 1.28x |
| 49152 | 1.40x | 1.38x | 1.36x | 1.31x | 1.11x | 1.02x |
| 16384 | 1.19x | 1.09x | 1.09x | 1.25x | 1.10x | 1.29x |

整体：

```text
中位数 speedup ≈ 1.30x
未加权平均 speedup ≈ 1.26x
范围 ≈ 1.02x ~ 1.42x
```

### 7.3 代表场景

| seq_len | requests | q_rows | GLM53 median(us) | QSFA median(us) | GLM53 speedup |
|---:|---:|---:|---:|---:|---:|
| 131072 | 128 | 512 | 643.965 | 914.563 | 1.42x |
| 131072 | 64 | 256 | 325.649 | 457.499 | 1.40x |
| 49152 | 128 | 512 | 635.361 | 889.918 | 1.40x |
| 49152 | 64 | 256 | 319.357 | 439.147 | 1.38x |
| 16384 | 128 | 512 | 634.576 | 755.918 | 1.19x |
| 16384 | 64 | 256 | 313.482 | 340.626 | 1.09x |

### 7.4 关键观察

#### 7.4.1 GLM53 对 seq_len 不敏感

相同 requests 下，GLM53 median 基本稳定：

```text
req=128:
  131072 -> 643.965 us
  49152  -> 635.361 us
  16384  -> 634.576 us
```

说明：

```text
GLM53 MTP attention 对 KV 长度不敏感
```

#### 7.4.2 QSFA 对 seq_len 更敏感

相同 requests 下，QSFA 随 seq_len 降低明显变快：

```text
req=128:
  131072 -> 914.563 us
  49152  -> 889.918 us
  16384  -> 755.918 us
```

所以：

```text
128K 场景 GLM53 优势最大
16K 场景 QSFA 追近，优势缩小
```

#### 7.4.3 小请求数噪声较大

小 requests 下：

```text
q_rows = 64 或 80
```

kernel grid 可能未完全打满，p90/max 波动明显。

例如：

```text
GLM53 seq_len=16384 req=32:
  median=163.297 us
  p90=330.151 us
  max=387.753 us
```

因此小 requests 点应以 median 为主，必要时增加 iters 或重复测试。

---

## 8. prefill / decode 对端到端的贡献判断

### 8.1 prefill 贡献

prefill 单算子：

```text
GLM53 ≈ 1.40x ~ 1.42x faster
```

说明 GLM53 attention kernel 在 prefill 阶段有稳定优势。

但当前多 prompt e2e 使用的是自然短句 prompt，prefill token 数很小，因此该优势在 e2e 中占比有限。

### 8.2 decode / MTP verify 贡献

MTP decode 单算子：

```text
整体中位数 ≈ 1.30x
128K 场景 ≈ 1.35x ~ 1.42x
16K 场景 ≈ 1.09x ~ 1.19x 为主
```

说明 GLM53 在 decode/MTP verify 阶段也有优势，但更依赖 KV 长度和 batch。

### 8.3 为什么 e2e 只有 +7%

```text
1. attention kernel 本身快，但 attention 在整网占比低
2. 当前 e2e prompt 短，prefill 贡献被压低
3. decode 阶段 kernel 优势受调度、采样、MTP draft/verify 摊薄
4. 其他模型算子和 Python/CPU 提交仍是主要成本
```

因此：

```text
prefill 1.4x + MTP decode 1.3x + attention ratio 1.7%~2.7%
=> 端到端 +7% 是合理结果
```

---

## 9. 单 prompt 结果：仅作参考

早期单 prompt A/B 曾观察到：

```text
QSFA  ≈ 13.0 output toks/s
GLM53 ≈ 20.2 output toks/s
speedup ≈ 1.56x
```

但该场景只有：

```text
Processed prompts: 1/1
```

固定开销占比高，不作为最终性能口径。

正式结论应使用 multi prompt 固定长度结果：

```text
GLM53 ≈ 1.07x QSFA
```

---

## 10. 建议后续验证

### 10.1 TTFT / TPOT

脚本：

```text
baseline_pruned32_tp1_mtp3_ttft_tpot.py
```

用途：

```text
TTFT: prefill + 首 token 调度延迟
TPOT: decode 阶段每 token 平均延迟
```

用于进一步确认：

```text
TTFT 是否体现 prefill 1.4x 优势
TPOT 是否体现 MTP decode 1.1x ~ 1.4x 优势
```

### 10.2 长 prompt e2e

当前 e2e 短 prompt 低估了 prefill 贡献。建议补：

```text
prompt_len = 4096 / 8192
max_tokens = 32
```

更容易观察 prefill 侧收益。

### 10.3 wall-clock 占比

如需 attention 占 generate 墙钟时间比例：

```text
attention_total_us / E2E_SUMMARY.elapsed_time_us
```

注意该值是近似值，因为 msprof 本身有 profiling 开销。

---

## 11. 最终表述

可直接用于报告：

```text
在 MTP=3、16 prompts、每个请求固定生成 128 tokens 的 offline 场景中，
GLM53 Hybrid 端到端 output throughput 平均约 191.4 toks/s，
QSFA baseline 平均约 178.9 toks/s，GLM53 约提升 7.0%，
生成阶段平均耗时约降低 6.5%。

msprof op_statistic 显示：
QSFA attention op 总耗时约 123.02 ms，平均 18.75 us/call，device ratio 2.699%；
GLM53 attention op 总耗时约 56.96 ms，平均 13.02 us/call，device ratio 1.678%。
GLM53 attention 总 device 时间约为 QSFA 的 46%，
单次 attention 平均耗时降低约 30.6%。

单算子 prefill benchmark 显示：
在 64K/128K KV、4K/8K/12K prompt、topk=2048 场景下，
GLM53 attention 约为 QSFA 的 1.40x ~ 1.42x，chunk 粒度影响小于 0.5%。

单算子 MTP=3 decode/verify benchmark 显示：
在 128K/64K/16K KV、requests=16~128 场景下，
GLM53 attention 速度比中位数约 1.30x，范围 1.02x ~ 1.42x；
128K 场景优势最稳定，16K 场景因 QSFA 对短 KV 更敏感而优势收敛。

attention kernel 的 kernel 级优势明显大于端到端收益，
原因是 attention 在当前整网 device 时间中的占比仅约 1.7%~2.7%，
且当前 e2e prompt 较短、decode/调度/采样开销占主导。
```
