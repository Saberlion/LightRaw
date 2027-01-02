# SAM ViT-b 编码器：XE90 单文件 `.om` 的探索（2026-12-26）

目的：让 XE90 用单个 `.om` 运行 SAM ViT-b 编码器，取代现在的 29 段链（每段都要加载和释放）。
**结论：还没有跑通。** 真正的限制不是之前以为的「特征图内存」，而是设备端编译器的分区规则，
见下面的「发现」。这里的脚本重建了丢失的预处理流程，后续可以接着用。

## 流程

```bash
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/sam_xe90
D=/home/w/cann92/work/samxe          # 工作目录（不入库）
mkdir -p $D/fix && cd $D
cp /mnt/c/workspace/LightRaw/src-tauri/libs/ohos/models/sam_vit_b_01ec64_encoder.onnx sam.onnx
bash $S/build.sh om                  # 1_prepare.py：量化算子转浮点 + ORT 检查 + golden，然后编译整图
bash $S/build_chunk.sh 5 om          # 4_four_d.py + 3_chunk_attention.py：四维转置改写 + 注意力分块，再编译
bash $S/build_chain.sh 3             # 可选：2_split.py 按块切成 4 段并逐段编译
```

| 脚本 | 作用 |
|---|---|
| `1_prepare.py` | 把官方导出的动态量化模型转成浮点图：`DynamicQuantizeLinear` + `MatMulInteger`/`ConvInteger` 换成 `MatMul`/`Conv`（权重按 `(q - zp) * scale` 反量化）；常量上的 `DequantizeLinear` 直接折叠；`Einsum`（相对位置注意力）改写成「扩展到相同批次形状的三维 MatMul」。输出与量化模型的余弦相似度是 0.99957 |
| `4_four_d.py` | 把设备不支持的五维、六维转置（共 40 个：每块 qkv 1 个、输出 1 个、窗口平移 1 个多）改成「形状重排 → 四维转置 → 形状重排」 |
| `3_chunk_attention.py` | 把每个块的注意力分块计算，降低中间数据：普通块按窗口分（每块必须是 12 的倍数，5 份即每份 60 个窗口）；4 个全局注意力块只把查询路径按行分（默认 4 份，每份 1024 个 token） |
| `2_split.py` | 按块的边界把模型切成若干段 |
| `build.sh`、`build_chunk.sh`、`build_chain.sh` | 上面各步的组合，都包含 ORT 等价性检查和 OMG 编译 |
| `transpose_census.py` | 统计模型里的转置（按维数和排列分组） |

设备工具在 `scripts/npu/device/`：`om_run_opt.c`（可设置运行时开关）、`om_run_chain.c`（顺序运行多个模型）、`om_contract.c`。

## 发现

1. **整图在 XE90 上会整体回退到 CPU。** 设备日志：
   `partitioner_strategy.cpp ToPartitionerList(347)::"Partition of type: NPUCL is more than 9, will rollback to CPU"`。
   设备端编译器把图切成 NPU 和 CPU 两类分区；NPU 分区超过 9 个时，整个模型改为在 CPU 上执行。
   之前记录的「整图 `.om` 占用约 17 GB、一次 18–20 秒」是这个回退的结果，不是 NPU 的内存需求。
2. **回退后在 CPU 上会崩溃。** 回退后的模型申请 2.44 GB 中间内存，DMA 分配失败
   （`dma_heap_alloc.cpp SetBufferName failed`），随后在 CPU 矩阵乘内核里段错误
   （`libcpucl_rom.so cpucl::MatmulKernel8X12X1`）。
3. **造成分区过多的节点。** 第一轮是 40 个五维、六维转置（`AscendCPermuteOpBuilder::CheckSupported: order list error`）；
   用 `4_four_d.py` 改写后不再被标记。之后剩下的是 `Reshape`（130 个）和 `ExpandDims`（29 个），
   它们仍然把图切到 9 个分区以上。这两个算子多数来自分块改写本身（每块都要重新塑形）和相对位置加法里的 `Unsqueeze`。
4. **按块切成 4 段不行。** 只含 3 个块的一段同样被回退。
5. **内存开关无效。** `DeviceMemoryReusePlan`（见 `om_run_opt.c` 的 `REUSE_PLAN`）对解码器的时间没有影响，对 SAM 也没有改变上述行为。
6. **注意力分块在数值上是正确的**：改写后的模型与浮点模型相比，余弦相似度 1.0，最大偏差 0；编译器估计的中间内存从 2.44 GB 降到 654 MB。

## 下一步

要让单文件方案成立，需要把每个模型里的 NPU 分区压到 9 个以内，也就是去掉绝大部分 `Reshape` 和 `ExpandDims`：

- 相对位置乘法的右操作数：设备会把「右操作数是常量」的批量 MatMul 放到 CPU 分区（回退后崩溃的正是 CPU 的常量矩阵乘内核）。
  `1_prepare.py` 现在用一个依赖模型输入的标量 1.0 乘上这个表（`dynamic_one`），让它不被折叠成常量。
   2026-12-26 上板结果：被标记的节点从 `Reshape` 130 个、`ExpandDims` 29 个降到 75 个和 14 个，回退后不再崩溃
   （整图在 CPU 上跑完，一次 21–24 秒，占用约 7 GB 内存），但**分区数仍然超过 9，整图还是回退到 CPU**。
- 相对位置加法：让 `Einsum` 改写的最后一个 `Reshape` 直接输出带单位轴的五维形状，省掉 `Unsqueeze`。
- 四维转置改写：合并相邻的 `Reshape`，尽量不新增节点。
- 如果仍超限，退回到「少量大段」的方案，保证每段分区数不超过 9。

在做到这一点之前，XE90 上继续使用 29 段链（每一段的分区数都满足要求）。
剩下的 `Reshape` 是模型结构里固有的（每个块都有多次形状重排），靠改写很难压到 9 个分区以内。
另外，单个注意力块在 NPU 上的中间数据本身就很大，现有 29 段链正是为此把 4 个全局注意力块各拆成了 4 份。

## Mate 80：全局 chunk 输出截断 + 连续 Reshape 折叠（2027-01-02）

从保留的 `sam_chunk5.onnx` 重建 16 个全局 query chunk：

1. `extract_global_chunk.py --chain-output` 在已有的 head-first `[1,12,1024,64]`
   Reshape 处截断，输出名与发布链 `sam4d_ch{B}_oc{C}` 一致；不再转到整图 Concat
   所需的 NHWC。用于整图分区控制的 `dynamic_one` 链替换为其精确常量 1，因此
   每段只需一个块激活输入。代表段对完整图 ORT（含输出布局变换）逐位一致。
2. `fold_consecutive_reshapes.py --verify` 每段再折叠 4 个直接相连的 Reshape，
   节点 49→45；全部 16 段均通过同输入 ORT 逐位验证。
3. `build_mate80_chunks.sh` 一键重建并生成 `mate80_chunks/sha256.txt`。

Mate 80 代表段从发布版约 206–214ms 降到 154–173ms，对发布版 cos=0.99999954、
0 NaN/Inf；profile 内核 27→18、layout 内核 19→10。29 段零输入链 run sum
约 4.95→4.16s，wall 约 12.83→12.09s。固定种子图像下候选对 CPU golden
cos=0.99999426、meanabs=0.00034064，略优于原链的 0.99999411/0.00034515。

`script/npu/mate80` 的独立链默认使用这些折叠段；设 `NPU_SAM_CHUNKS=original`
可回退发布版做 A/B。此路径不改变 XE90 单图探索结论，也不表示 release/HAP
模型包已被替换。

窗口块不要把上述结果直接外推：block1 重建后虽可折 29 个连续 Reshape（266→237），
但设备约 200ms，仍慢于发布段约 151–165ms；数值 cos=0.99999134、0 NaN/Inf，
因此未采用。`--whole-block` 仅保留作后续诊断，发布窗口段继续生效。
