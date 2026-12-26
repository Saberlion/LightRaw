# LaMa 快速擦除：XE90 NPU 适配（2026-12-26）

背景：应用里的 `lama_fp32w.om` 在 X90 和 XE90 上都被设备回退到 CPU 执行（见 `docs/npu/NPU_ROUTING_TABLE.md`）。
产生那个 `.om` 的改写脚本在 2026-12-25 的清理中丢失，这里从应用使用的 `lama_fp16.onnx` 重新开始。

**结果（2026-12-26 用户决定：接受精度误差并记录）：XE90 上整图 `.om` 在 NPU 上运行约 0.84 秒（ONNX Runtime 4 线程 10.8 秒，快 12.9 倍）。
随机输入上输出与参考一致；自然图像修复区域里有少量像素偏差明显（见「精度」两节）。该误差已被用户接受（`docs/npu/LAMA_XE90_ACCURACY_ACCEPTANCE.md`），
模型 `lama_xe90.om` 已接入 XE90 的 NPU 路由（X90 不变）。**

## 流程

```bash
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/lama_npu
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
D=/home/w/cann92/work/lama; mkdir -p $D && cd $D
cp /mnt/c/workspace/LightRaw/npu-models/onnx/lama_fp16.onnx .
$PY $S/1_static.py lama_fp16.onnx lama_s768.onnx               # ① 固定输入尺寸、fp32 权重、整理类型转换、折叠 Shape
$PY $S/2_ffc_rewrite.py lama_s768.onnx lama_ffc.onnx           # ② 36 个频域变换改写
$PY $S/3_rescale.py lama_ffc.onnx lama_rs.onnx                 # ③ 残差网络整体缩小到 1/32
$PY $S/verify.py lama_s768.onnx lama_rs.onnx 0 fix             #    ONNX Runtime 核对等价（cos 1.0）
$PY $E/6_unshare_inits.py lama_rs.onnx lama_xe90.onnx          # ④ 每个使用点一份独立的权重副本
bash $E/4_omg_compile.sh $D/lama_xe90.onnx lama_xe90 om        # ⑤ 编译成 .om（FP32 权重，218 MB）
```

| 脚本 | 作用 | 为什么 |
|---|---|---|
| `1_static.py` | 动态输入固定为 768²；fp16 权重转 fp32；「转成 fp16」的类型转换改成「转成 fp32」；`Shape` 节点折叠成常量；onnxsim | 编译器前端不接受带 start/end 的 `Shape`、带 allowzero 的 `Reshape`；原始导出不是拓扑有序的 |
| `2_ffc_rewrite.py` | 每个频域变换从 67 个节点改写成 26 个：只用「激活在左、常量在右」的矩阵乘、保持批次维的转置、拼接、连续切片和卷积；没有 Unsqueeze/Squeeze、5 维张量、Gather、带步长的切片 | XE90 设备编译器把这些形式都放到主机上执行，分段一多就整体回退到 CPU |
| `3_rescale.py` | 把输入卷积之后、解码器之前的残差网络整体乘以 1/32（卷积的权重和偏置、BN 的参数、矩阵乘的常量按比例折算），解码器的第一个转置卷积再乘回 32 | 自然图像下这段网络的激活值达到 6.5e5，超过 fp16 的上限 65504，会被截断 |
| `6_unshare_inits.py` | 共用的常量每个使用点各一份副本 | 共用权重会让设备上第二个使用点算错（防抖修复模型上确认过） |
| `op_micro.py` | 逐个测试算子写法在 XE90 上是否被放到 NPU 上、结果是否正确 | 决定 ② 用哪些写法 |
| `verify.py`、`natural_input.py`、`pick_nodes.py`、`conv_gains.py`、`transform_test.py` | ONNX Runtime 等价性核对；生成自然图像测试输入；选探测节点；列出各卷积的增益；单独核对一个频域变换 | 验证工具 |

### ② 的改写内容

一个频域变换（C=192 通道，H=W=96，F=49，s=√96）在原始导出里的运算是：

- 第 1 步（沿 W 轴的 FFT）：`Rr = X @ cos / s`，`Ri = X @ sin / s`
- 第 2 步（沿 H 轴）：`A = (cosH·Rr − sinH·Ri) / s`，`B = (sinH·Rr + cosH·Ri) / s`
- 第 3 步：`[P; Q] = 拆开(Relu(1×1 卷积(交错堆叠(A, B))))`
- 第 4 步（沿 H 轴）：`E = (cosH·P − view6·Q) / s`，`D = (view6·P + cosH·Q) / s`
- 第 5 步（厄米对称）：`cat1 = [E | 翻转(E[1:-1])]`，`cat2 = [D | −翻转(D[1:-1])]`
- 第 6 步（沿 W 轴的逆 FFT）：`Y = (cosH·cat1 − view6·cat2) / s`，`Y` 加回输入

改写后的做法：

- 第 2、4 步在转置布局 `[C, F, H]` 里改成右乘：`[Rrᵀ | Riᵀ] @ [[cosHᵀ], [−sinHᵀ]]`，一次拼接加两个矩阵乘。
- 第 3 步把 A、B 沿通道轴拼接，并重排卷积权重（输入通道 `c + j·C` 对应原来的 `2c + j`，输出通道变成 `[P | Q]`），再用两个连续的通道切片取出 P、Q。
- 第 5、6 步合并成对 E、D 的两个矩阵乘：厄米翻转只是转置后逆 FFT 矩阵的行重排。
- 除以 s 的运算折进常量里。

注意：左侧矩阵的批次维少于右侧操作数时，ONNX Runtime 的形状推断会拒绝这种矩阵乘，所以只能用右乘。

## 设备上的检查

- 「模型无法加载（restore failed）」且日志停在 `GetNodeNameAndIndex`：原因是**常量的名字和某个节点的名字相同**。改写脚本早期把第 2 步的矩阵乘节点命名为 `ffc_..._b`，卷积的偏置常量也叫 `ffc_..._b`，设备反序列化时找不到对应的节点。
  现在常量统一用 `k_` 前缀。排查方法：把常量全部改成通用名字后能加载，再逐步缩小范围。
- 判断是否回退到 CPU 的方法见 `../shake_xe90/README.md`（先调大日志缓冲区）。

## 结果

| 输入 | NPU（XE90，`om_run_perf`，PerfMode 4） | ONNX Runtime，4 线程 | 与参考相比 |
|---|---|---|---|
| 固定种子随机噪声（seed 0，[0, 1]） | 835–842 ms（5 次） | 10.8 s | cos 0.99999908，平均绝对偏差 0.11（0–255 刻度），最大 5.0，NaN/Inf 0 |
| 自然图像（截图中心裁剪 768²）加两个圆形遮罩 | 836–842 ms | — | 遮罩外完全一致；遮罩内平均绝对偏差 0.59，99 分位 5.8，36,710 个像素中 434 个偏差大于 10，1 个像素偏差 236 |

参考值是 WSL 上的 ONNX Runtime 运行原始 `fftformer_realblur_j_rapidraw.onnx`（fp32）得到的输出。

## 精度：已接受（2026-12-26 用户决定）

同一个自然图像输入的遮罩内结果（36,710 个像素，0–255 刻度）：

| 运行方式 | 平均绝对偏差 | p99 | 最大 | 偏差 >10 的像素 |
|---|---|---|---|---|
| 参考：ORT fp32 运行原始模型 | — | — | — | — |
| 应用现用的 CPU 模型 `lama_fp16.onnx` | 0.16 | 1.8 | 9.6 | 0 |
| **XE90 NPU，本目录的 `.om`** | **0.59** | **5.8** | **235.9** | **434**（1 个 >50） |
| ORT 模拟「每个节点输出舍入到 fp16、算子内部 fp32」 | 0.034 | 0.21 | 1.11 | 0 |
| 全 CPU 执行本目录的 `.om`（见下，非 NPU） | 0.0009 | 0.010 | 0.15 | 0 |

`fp16_sim.py` 把 `lama_rs.onnx` 的每个节点输出 Cast 到 fp16 再回到 fp32 用 ORT 跑（算子内部仍是 fp32），
平均偏差只有 0.034，比 NPU 的 0.59 小 17 倍。**所以差距不是「中间结果存成 fp16」本身，而是 NPU 算子内部的运算
比 fp16 存储再舍入还要粗**（多半是 MatMul/Conv 的累加精度低；同形状的 1×1 Conv 与 MatMul 误差完全一样，
说明用的是同一个核）。

### 逐算子测量

都用自然图像那次 ORT 运行里 dump 出来的真实张量（`dump_intermediates.py`，存到 `tail/`），
在设备上跑单算子，对照 ORT fp32。「fp16-理想」= 输入 fp16、fp32 累加、输出 fp16 的 ORT 模拟。

| micro test | 形状 | device relRMS | fp16-理想 | 倍数 |
|---|---|---|---|---|
| `tail_micro.py` 最后 7×7 Conv（含 sigmoid 之后） | [1,64,774,774] | sigmoid 输出最大误差 0.74/255，>10 的像素 0 | — | 不是问题 |
| `tail_micro.py` 三个 ConvTranspose | — | 6.3e-4 … 1.05e-3 | — | 不是问题 |
| `ffc_block_micro.py` b138 整块（含残差 Add） | [1,192,96,96] | 2.39e-3 | ~3e-4 | ~8× |
| `mm_probe.py` 稠密随机 MatMul，K=24→384 | [512,K]@[K,96] | 4.06e-4 → 7.90e-4 | ~1.4e-4 | 3–6× |
| `mm_a` = flat1 @ MA | [9408,192]@[192,96] | 2.24e-3 | 3.17e-4 | 7.1× |
| `mm_b` | 同上 | 4.79e-3 | 3.93e-4 | 12.2× |
| `mm_e` | [9408,192]@[192,96] | 5.4e-4 | 3.1e-4 | 1.7× |
| `mm_y` | [1,192,96,98]@[98,96] | 6.6e-4 | 3.8e-4 | 1.8× |
| `conv1`（Part 3 的 1×1 Conv 384→384） | [1,384,49,96] | 7.6e-4 | 2.7e-4 | 2.8× |

relRMS = ‖dev−gold‖ / ‖gold‖。

试过但**没有用**的：

- 把 `mm_a` 的 K 拆成 2 / 4 / 8 段分别乘再相加（`mm_split_micro.py`）：2.24e-3 → 3.00e-3 / 3.34e-3 / 4.49e-3，更差。
- 把 `mm_a` 和 `mm_b` 合成一个 N=192 的 MatMul（`mm_ab_merge.py`）：2.97e-3。
- 把 `mm_a` 写成等价的 1×1 Conv（`mm_a_as_conv2.py`，通道 = 2H、空间 = (C,F)）：2.2384e-3，和 MatMul 一模一样。
- 输入 / 权重整体 ×8（`mm_a_w8`）：2.2386e-3，完全一样（fp16 是浮点，缩放不改变相对精度）。
- 反过来写成 `MAᵀ @ flat1ᵀ`（`mm_transposed.py`，[96,192]@[192,9408]）：**几乎精确（误差 0）**，但它跑在 CPU 上：
  设备日志 `partition type NPU:0, CPU:1`，单算子 7.7 ms（原 MatMul 1.5 ms）。把全部 36 个块换成这种写法后，
  设备日志报 `Partition of type: NPUCL is more than 9, will rollback to CPU`，**整图回退 CPU，Run 9.0 s**；
  此时遮罩内平均偏差 0.0009 —— 那是 CPUCL fp32 的精度，不能算 NPU 的结果。
- 混合：只把**最后 8 个块**的 Part-2 matmul 换成 CPU 写法（`FFC_PART2_T_FROM=28`）：Run 1.59 s，平均偏差 0.5865 —— 没变。
- 混合：只把**最前 8 个块**换掉（`FFC_PART2_T_FROM=0 FFC_PART2_T_TO=8`）：Run 1.49 s，平均偏差 0.5873 —— 没变。

  这两个变体没有触发回退（NPU 分区没有超过 9 个），确实是 8 个块走 CPU、其余 28 个块走 NPU。
  结果完全没变，说明 **误差不是 Part-2 那几个矩阵乘造成的**，是全图各处的误差一路累积。

也试过：把第 5+6 步合成一个 K=98 的 MatMul（`k_M6`）。精度 0.5879 → 0.5874 没变，耗时 840 → 1063 ms
反而慢了 27%，已还原（现在脚本里是原来的两个 MatMul + Sub）。

### 第二轮诊断（2026-12-26 下午）

**高增益卷积同样比 fp16-理想差 2–8 倍**（`block_range_dump.py` 列出块内每个节点的范围，`conv_micro.py` 逐算子测）：

| 单算子 | 形状 | device relRMS | fp16-理想 | 倍数 |
|---|---|---|---|---|
| `node_Conv_10340` 1×1 192→384 | [1,192,96,96] | 5.68e-4 | 2.87e-4 | 2.0× |
| `node_Conv_10347` 1×1 384→192 | [1,384,96,96] | 1.04e-3 | 3.59e-4 | 2.9× |
| `node_Conv_10342` 3×3 384→128 | [1,384,98,98] | 2.06e-3 | 2.54e-4 | 8.1× |
| `node_Conv_10372` 3×3 128→128 | [1,128,98,98] | 1.21e-3 | 2.18e-4 | 5.5× |
| `node_Conv_10375` 3×3 128→384 | [1,128,98,98] | 1.29e-3 | 2.18e-4 | 5.9× |

这个块里 `convg2l` 的输出最大 256、rms 5.4（增益约 60×）；和 MatMul 一样，误差随增益/相消一起放大。

**运行时开关和缩放都改不了数值**（`om_run_optout` = 增加输出落盘的 `om_run_opt`）：

- PerfMode 0..4：3007 / 2629 / 1876 / 964 / 835 ms，**输出逐位相同**（mean 0.5879）→ 只影响速度。
  应用里 LaMa 用 `OmModel::new(path, -1)`（不设 perf mode）；如果真接新模型，0.84 s 只在 PerfMode 4 下成立。
- `NPU_CORES` 1..4：835–839 ms，输出相同。
- 缩放：1/16 → mean 0.6136，1/32 → 0.5879，1/64 → 0.6158；三份输出误差的相关系数 0.993，
  把三份平均（0.6034）也没用。1/32 已是这三个里最好的。

**误差是 logit 上的平滑误差，不是少数坏点**：把输出反 sigmoid 回 logit（只在 0.5–254.5 的过渡像素）——
logit 误差 mean 0.077、p99 0.48、max 6.57；|logit| 0–1 时 mean 0.030，3–5 时 0.096。
231 个「任一通道 >10」的像素，其最差通道的 |gold logit| 全部 ≤5（中位数 1.39）→ 是 sigmoid 最陡处
把 0.05 的 logit 误差放大成 10+。
遮罩内 PSNR 43.70 dB（MSE 2.774），231/36,710 像素（0.63%）>10；通道 B 最差（434 个通道值 >10 里 222 个在 B）。
对照：`bf16_sim.py`（同样 fp32 算子、把每个节点输出舍入到 bf16）mean 0.288、max 36、2 个像素 >10
—— NPU 比「每一步都舍入到 bf16」还差一点。

### 结论

- XE90 的 NPU 只有 fp16 的矩阵/卷积运算：OMG 没有 precision 选项；运行时的
  `HIAI_HCL_ModelBuildOptions_SetPrecisionModeOption` 在 DDK 头文件里注明「当前对 CPUCL 生效」。
  实测每层误差比 fp16-理想大 2–12 倍，36 个频域块和 3 个转置卷积一路放大，最后在少数像素上变成 10–236 的偏差。
- **2026-12-26 用户决定接受上述误差并记录**（`docs/npu/LAMA_XE90_ACCURACY_ACCEPTANCE.md`）：XE90 的 LaMa 快速擦除改用本 `.om`
  （`lama_xe90.om`，PerfMode 4，已进 `$releaseNpuModels` 与 manifest）；X90 继续 `lama_fp32w.om`（回退 CPU）。
- 要同时做到快和准，只能靠更精确的自定义算子，或者在「NPU 分区 ≤ 9」的限制下做混合执行；
  上面的块级混合实验收益为 0。
- 复现的中间文件在 WSL `/home/w/cann92/work/lama/`（`tail/`、`tailmicro/`、`tailmicro2/`、`mmprobe/`、`mmsplit/`、`mmT/`、`mmab/`、`mmconv/`、`mmconv2/`）。

诊断脚本（都在本目录）：

| 脚本 | 作用 |
|---|---|
| `dump_intermediates.py` | 用固定输入跑 ORT，把指定节点的输出和质量存成 `.bin` / `.shape`，给单算子测试用 |
| `tail_micro.py` | 用真实张量搭「最后 7×7 Conv / 三个 ConvTranspose / Sigmoid」的单算子模型 |
| `ffc_block_micro.py` | 用真实张量搭一个完整 FFC 块（b138）和 `mm_a` / `mm_b` / `conv1` / `mm_e` / `mm_y` 的单算子模型 |
| `fp16_sim.py` | 把模型每个节点输出加一次 fp16 舍入，用 ORT 跑出「fp16-理想」结果 |
| `mm_probe.py` | 稠密随机 MatMul，K 从 24 到 384 的精度曲线 |
| `mm_split_micro.py` | 把 `mm_a` / `mm_e` / `mm_y` 的 K 拆成 2/4/8 段再相加 |
| `mm_ab_merge.py` | 把 `mm_a`+`mm_b` 合成一个 N=192 的 MatMul（另有 ×8 缩放的 `mm_a_w8`） |
| `mm_as_conv.py`、`mm_a_as_conv2.py` | 把 `mm_a` 写成等价的 1×1 Conv（两种空间布局） |
| `mm_transposed.py` | 写成 `MAᵀ @ flat1ᵀ`（会落到 CPU） |

`2_ffc_rewrite.py` 里保留了实验开关：`FFC_PART2_T=1` 把全部块的 Part-2 改成转置写法（整图回退 CPU），
`FFC_PART2_T_FROM` / `FFC_PART2_T_TO` 只改一段块（混合实验）。默认关闭，不影响正常构建。

## X90

X90 上不做：之前测得 NPU 版本（5.17 秒）与 CPU 回退（5.08 秒）耗时相同；这里的 `.om` 在 X90 上不能使用。

**2026-12-26 实测 `lama_xe90.om` 在 X90（`3QC0124C03000184`）**：能加载，`partition type NPU:1, CPU:0`（没有回退 CPU、0 个 unsupported 节点），但运行 ~6.84 s 后失败：
`Model Execute failed: errCode=0x56060020`；`Report: … [executor_convTranspose_fp16_tiling1_cutHW_fp16out_filterL0], err=0x56060020` → **失败点是解码器的 ConvTranspose 核**；
`Run = 1443629064 (0x560c0808)`，没有输出。PerfMode 0 / 2 / 3 / 4 同样失败（17.3 / 14.4 / 7.8 / 6.8 s）。
所以 X90 保持 `lama_fp32w.om`（回退 CPU，5078 ms）；要上 NPU 得先把 ConvTranspose 改写成 X90 能接受的等价形式（如 upsample + conv），
而历史上 X90 的 NPU 版本的耗时与 CPU 几乎相同，收益存疑。
