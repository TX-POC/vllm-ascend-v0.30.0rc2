# GLM53 Hybrid 在 KVAF Decode 中的页表寻址

**同一个局部槽号可以属于多个请求。** GLM53 读取 KV 前，必须用当前层、当前请求的 HBM 页表把槽号转换成物理行号。转换在 Python 适配层执行一次，kernel 使用转换后的行号计算字节偏移。

## PR !81 的问题

在 `v0.30.0rc2` 的 PR !81 中，纯 Decode 调用把 `self.run()` 返回的 `mapped` 标为 `indices_are_physical=True`，跳过了适配层查表。此时 GLM53 kernel 已改为直接按物理行号读取 KV。即使调用方传入了 `block_table`，也没有执行地址转换。

混合批次中的 Decode 逐请求调用适配层，原本就会查表。修复后两条路径都传入局部索引、对应的页表和逻辑序列长度。删除了跳过查表的开关和按页表宽度缓存的 `_glm53_bounds`。QSFA 仍由其算子消费页表。

## 三种索引与调用边界

| 阶段 | 数据 | 含义 |
| --- | --- | --- |
| Indexer | `token_id` | 请求序列中的逻辑 token 位置 |
| KVAF 选择与取回 | `slot` | 请求内的缓存槽号，可能来自热缓存、ABC 环或驻留区 |
| 层交错 | `mapped = slot * width + lane` | 当前层的请求内索引，已经包含层偏移 |
| GLM53 Python 适配层 | `physical_slot` | 相对于当前 `key` 张量起始位置的物理行号 |
| GLM53 kernel | `physical_slot * 656` | Packed C8 KV 的字节偏移 |

LIFetchV2 生成 Fetch 写入目标时已经解析物理位置，但返回给 SFA 的索引仍在请求内编号。普通 LIDU 路径也遵循相同约定。

1. [KVCachePolicy.attention](../../../vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py) 使用 `_pages_for(layer, attention=True)`。该接口选择当前层对应的页表，处理层间交错和分层热缓存。不能直接替换成 Indexer 的页表或未展开的 `resident_tables`。
2. [HBMLayout.attention_indices](../../../vllm_ascend/distributed/kv_transfer/kvaf/hbm_layout.py) 将层偏移编码进局部槽号。对已经交错的 `mapped`，后续无需再次乘 `width` 或加 `lane`。
3. [BaseDeviceAdaptor._execute_glm53_hybrid_sparse_mla](../../../vllm_ascend/device/device_op.py) 根据累计 query 结束位置选择页表行，转换索引，再调用 Torch 算子。直接调用 `torch.ops._C_ascend.npu_glm53_hybrid_sparse_mla` 时，调用方必须传入物理行号。
4. [GLM53 kernel](op_kernel/glm53_hybrid_sparse_mla_kernel.h) 检查物理行号和字节范围。放宽范围检查无法修复读错页的问题。

## 两个请求的计算示例

取页大小 `P = 128`、交错宽度 `width = 4`、当前层偏移 `lane = 1`。原始页表中，A 使用物理页 `[2, 6]`，B 使用 `[7, 3]`。每个原始物理页 `p` 对应连续的四个交错页 `4p … 4p+3`。

| 请求 | 传给 attention 的展开页表 |
| --- | --- |
| A | `[8, 9, 10, 11, 24, 25, 26, 27]` |
| B | `[28, 29, 30, 31, 12, 13, 14, 15]` |

以下标量公式用于核对地址。实际实现以设备张量批量查表。

```python
def physical_slot(mapped, request_pages, page_size=128):
    page, offset = divmod(mapped, page_size)
    if mapped < 0 or page >= len(request_pages):
        return -1
    return request_pages[page] * page_size + offset
```

| 原始局部 slot | 交错后 mapped | 旧纯 Decode 两个请求都读 | A 正确物理行 | B 正确物理行 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 13 | 13 | 1037 | 3597 |
| 127 | 509 | 509 | 1533 | 4093 |
| 128 | 513 | 513 | 3073 | 1537 |
| 130 | 521 | 521 | 3081 | 1545 |

例如 B 的 `slot = 130` 对应 `mapped = 521`，查展开页表的下标 4 得到 12，页内偏移为 9，最终读取 `12 * 128 + 9 = 1545`。用写入路径的顺序核对，先查原始页表，再交错，也得到 `(3 * 128 + 2) * 4 + 1 = 1545`。

即使只有一个请求，分配的首页也可能非零。固定槽位模式还需要包含 owner 的起始位置。两种情况下都应使用相应的页表。

## MTP 和边界条件

- `actual_seq_lengths_query` 存储累计结束位置。值为 `[1, 5]` 时，第 0 行查 A 的页表，第 1 到 4 行查 B 的页表。混合批次按 Decode 子批次的顺序选择页表行。
- `topk_length` 的形状为 `[T]`，每个 query 一项。上游保证因果可见性，有效项连续放在行首。负索引及超过页表列范围的索引保留为 `-1`。
- `seqused_kv` 的形状为 `[B]`，每个请求一项。它和 `s_kv_max` 均使用当前 KV 缓冲区的物理行数 `key.shape[0] * key.shape[1]`。请求逻辑长度和单行页表宽度都不能限制物理页号。

## FULL Decode 预热中的对齐异常

在 MTP=3、KVAF LI Fetch、跨层预取和 `FULL_DECODE_ONLY` 配置下，开启 GLM53 Hybrid 的两个开关后，!87 首版在图捕获预热阶段报 AIV 340（VEC 访问 UB 地址未对齐）。相同配置的旧版本和关闭 Hybrid 的对照组都能启动。8 张卡的 plog 均将故障定位到 `GatherV2_*_high_precision_2000000008`。预取流的 `BatchGet` 在同步时上报异常，调用栈中的当前层还未运行 SFA。

最可能的触发点是首版的 `block_table_glm53.index_select(0, row_to_req)`。它把每请求一行的页表展开到每 query 一行。[Ascend 适配层](https://github.com/Ascend/op-plugin/blob/master/op_plugin/ops/opapi/IndexSelectKernelNpuOpApi.cpp) 调用 `aclnnIndexSelect`，[CANN 9.1 的实现](https://gitcode.com/cann/ops-nn/blob/9.1.0/index/gather_v2/op_api/aclnn_index_select.cpp) 在 Regbase 路径选择 `GatherV2`。后续 `table.gather(1, safe_blocks)` 负责按列取页号，两步的输入和输出形状不同。

以 [CANN 9.1 的分块逻辑](https://gitcode.com/cann/ops-nn/blob/9.1.0/index/gather_v2/op_host/arch35/gather_v2_tiling.cpp) 和 64 个 AIV 为例，可以交叉核对两份日志。

1. `resident_threshold=32768` 加 3 个推测 token，按 128 个 token 一页计算需要 257 页。四层交错后每行有 1028 个 `int32`，即 4112 字节。49152 个描述符与 24 行、每行 2048 个槽位相符。
2. 取 6 个请求、每请求 4 行，`index_select` 将 `[6, 1028]` 展开到 `[24, 1028]`。24 小于 64 的一半，按二维 SIMT 路径、每次 8 字节访问计算，[tiling key](https://gitcode.com/cann/ops-nn/blob/9.1.0/index/gather_v2/op_kernel/gather_v2_apt.cpp) 为 `2000000008`，与 plog 一致。
3. 输出共 `24 × 4112 / 8 = 12336` 个访问单元，按每核 256 个分配，需要 49 个核，和 DP0 日志中去重后的报错核数一致。这个推算支持定位到页表展开。实际 CANN 版本和输入形状仍需真机核实，不能从 GM 行宽直接推断 UB 内哪条指令未对齐。

启用 Triton 时，KVAF Decode 在 [map_glm53_slots](../../../vllm_ascend/ops/triton/glm53_slot_mapping.py) 中一次完成请求归属、物理页查找、有效长度和容量写入。每个程序处理一行 query，按原始页表宽度寻址，避免先展开成 `[T, 1028]` 再执行 `gather`。累计结束位置和页表值均从设备读取，图回放时可以变化。

## 两个请求交错时的 Decode

!89 的 `272432453` 用整批的 `only_decode` 选择 Triton。请求 A 已进入 Decode、请求 B 仍在 Prefill 时，`only_decode=False`。此时 [KVCachePolicy.attention](../../../vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py) 先收集 Decode 请求执行 `self.run(layer, selected, native_meta, local)`，再逐请求调用 SFA。A 也会回到 PyTorch 的页表展开路径。

双请求日志中的调用栈经过上述 `self.run`，在后续层的 `BatchGet` 同步时报 AIV 340。8192 个描述符与 4 行、每行 2048 个槽位相符。若将一行 1028 列的页表展开到 4 行，按上述 CANN 分块方式计算，`4 × 4112 / 8 = 2056` 个访问单元，每核分配 128 个，需要 17 个核。日志里恰有 17 个核报错，故障 PC 相对起点的偏移均为 `0x418`。这支持页表展开的判断，仍需本次 plog 的 `fault kernel_name` 确认具体算子。

现在每次 SFA 调用都明确标记当前请求是否为 KVAF Decode。`kvaf_decode` 只选择查表实现，两条实现都会执行一次映射。

| 当前调用 | 页表 | GLM53 启用 Triton 时 |
| --- | --- | --- |
| 整批 Decode | 当前层的批量页表 | Triton 批量查表 |
| 混部混合批次中的 Decode | 按 Decode 顺序取当前请求的一行 | Triton 单请求查表 |
| PD 分离 D 侧混合批次中的 Decode | 按 Decode 顺序取相邻请求对应的多行 | Triton 按组查表 |
| 混合批次中的 Prefill | 当前请求的上下文页表或驻留页表 | 保留 PyTorch 查表 |

PD 分离沿用相同的 GLM53 和 MTP 开关。D 侧的 `PDCachePolicy._prepare_mixed_attention` 会把相邻 Decode 请求分组，组内使用相对累计 query 结束位置。例如 A、B 各有 1、4 行 Decode，随后是一次 Prefill 回放，再接 C、D 各 2、1 行 Decode。两组分别使用 `[1, 5]` 和 `[2, 3]`，查紧凑 Decode 页表的前两行和后两行。逻辑序列长度仍按原始五个请求的顺序切片。首 Token 稀疏回放若已归入 Decode，也使用该映射。

原生 Prefill 和未安装 Triton 时仍走 PyTorch 查表，QSFA 自行消费页表。不能通过 query 数判断请求阶段，短 Prefill 和 MTP Decode 都可能只有 4 行。

## 验证方法

在仓库根目录、已配置 vLLM 和配套 KVIP 的环境中执行以下命令。

```bash
python -m pytest -q \
  tests/ut/kvaf/test_prefill.py::TestWindow::test_glm53_decode_pairs_local_slots_with_request_pages \
  tests/ut/kvaf/test_prefill.py::TestWindow::test_prefill_history_read_once_and_mixed_decode_uses_hot \
  tests/ut/device/test_device_op.py::test_glm53_maps_slots_by_request \
  tests/ut/device/test_device_op.py::test_glm53_kvaf_decode_non_aligned_pages \
  tests/ut/device/test_device_op.py::test_glm53_mixed_prefill_and_no_triton_keep_torch_lookup
python -m pytest tests/ut/kvaf tests/ut/kvip -vv --tb=short
```

前两个用例检查请求重排后的写入地址，以及 4 行 Decode 和 131 行 Prefill 交错时各自的页表和阶段标记。适配层用例拦截传给 Torch 算子的索引，以写入端的计算顺序作为参考，覆盖宽度 1 和 4、非连续页、跨页和无效索引。融合查表用例在 NPU 或 Triton 解释器上运行，覆盖纯 Decode 和混合批次中的单请求 Decode。最后一组验证短 Prefill 和无 Triton 时的回退行为。

### !87 的 CPU 验证结果

基线为 `v0.30.0rc2` 的 `2bd71a980`，配套 KVIP 为 `0b9f2d85`。在 Linux、Python 3.12、PyTorch 2.10 CPU 上验证。由于环境未安装 vLLM，使用 `--noconftest` 跳过全局测试初始化，适配层测试用替身加载缺失的运行时依赖并拦截 NPU 算子。

| 检查 | 结果 |
| --- | --- |
| KVAF 和 KVIP 单测，含请求重排用例 | 264 项通过，1 项需要 NPU，已跳过 |
| GLM53 适配层参数化用例 | PyTorch 6 项通过，Triton 3.6 CPU 解释器 3 项通过 |
| 对比 `6bf319405` 和 `3c7487740` 的 PyTorch 调用 | 同一组输入下，纯 Decode 从各调用一次 `aten.index_select` 和 `aten.gather` 变为两者均未调用。49152 个索引、24 个有效长度和 6 个容量值一致 |
| 复用输入张量并改变页表和 query 结束位置 | Triton 解释器 64 组、2452 行与写入端公式一致 |
| 额外的 CPU 地址对照实验 | 纯 Decode 从 0/18 组匹配变为 18/18，逐请求 Decode 保持 18/18 |

### !89 的混合批次验证

在 `b288f960f` 上应用混合批次修复，使用 KVIP `fa6bf1d1` 和相同的 CPU 测试环境。KVAF/KVIP 单测 267 项通过，1 项依赖 NPU 跳过。GLM53 适配层 12 项通过，其中 4 项使用 Triton 解释器。

- 对照修复前后相同的 8192 个输入索引，混合批次中的 Decode 从各调用一次 `aten.index_select` 和 `aten.gather` 变为两者均未调用。物理槽号、有效长度和容量逐项一致。Prefill 的调用和输出保持一致。
- 将 4 行 Decode 和 131 行 Prefill 分别按两种顺序送入缓存策略和适配层，只有 Decode 调用融合查表。Decode 物理行与 `write_slots` 一致，Prefill 仍按上下文顺序读取。

### 真机验收

这些用例验证到 Torch 算子入口。CPU 解释器无法验证 Ascend 的 UB 对齐和 ACLGraph。已有 !81 算子的环境无需重新编译 OPP。先在 Ascend 950 上运行 `test_glm53_kvaf_decode_non_aligned_pages`，确认实际执行了 4 项。随后保持原有 CPU 服务、MTP=3、最大并发 28、跨层预取和 FULL Decode 配置，执行以下命令。

```bash
VLLM_ASCEND_ENABLE_GLM53_HYBRID=1 VLLM_ASCEND_GLM53_ALLOW_MTP=1 \
  bash scripts/start_vllm_server.sh
```

确认全部图捕获完成后，让请求 A 持续生成，在 A 已开始输出时提交超过一个 Prefill 分块的请求 B。确保同一个 DP worker 在同一步处理 A 的 Decode 和 B 的 Prefill。两个请求分到不同 worker 时无法覆盖这条分支。至少重复三轮，覆盖两请求随后都进入 Decode 的过程。

若仍报错，从本次启动打印的 `Ascend logs` 目录提取首条带 `fault kernel_name`、`kernelName` 或 `task_id` 的设备错误。精度验收还需按 [启用说明](README.md#2-启用说明) 分别运行普通 Decode 和 MTP，覆盖并发请求重排、页复用及图回放。固定输入和 Top-K 选择，核对每行读取的 KV 与写入位置一致，再比较 GLM53 与 QSFA 的 attention 输出。
