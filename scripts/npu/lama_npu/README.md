# LaMa 快速擦除：XE90 NPU 适配（2026-12-26）

背景：应用里的 `lama_fp32w.om` 在 X90 和 XE90 上都被设备回退到 CPU 执行（见 `docs/npu/NPU_ROUTING_TABLE.md`）。
产生那个 `.om` 的改写脚本在 2026-12-25 的清理中丢失，这里从应用使用的 `lama_fp16.onnx` 重新开始。

**结果（2026-12-26 用户决定：接受精度误差并记录）：XE90 上整图 `.om` 在 NPU 上运行约 0.84 秒（ONNX Runtime 4 线程 10.8 秒，快 12.9 倍）；2026-12-29 起 FFC 的宽度拼接换成转置，降到 0.66 秒（快 16 倍），输出逐字节相同，见文末。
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
$PY $S/11_x90_ffc_concat_to_transpose.py lama_xe90.onnx lama_xe90t.onnx   # ⑤ 36 个 FFC 块里 72 个宽度拼接换成转置（2026-12-29，逐位等价）
bash $E/4_omg_compile.sh $D/lama_xe90t.onnx lama_xe90 om        # ⑥ 编译成 .om（FP32 权重，218 MB）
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

**2026-12-26 已解决：`lama_x90.om` 在 X90 上跑 NPU，2.41 秒（PerfMode 4；CPU 路径 5.08 秒，ORT 7.62 秒）。2026-12-29 上午降到 1.59–1.63 秒，同日下午降到 0.90 秒，并把遮罩内的 PSNR 从 43.70 dB 提高到 56.89 dB，见本节末尾。**

原 `lama_xe90.om` 在 X90（`3QC0124C03000184`）上能加载（`partition type NPU:1, CPU:0`，0 个 unsupported），但运行 ~6.84 s 后失败：
`Model Execute failed: errCode=0x56060020`；`Report: … [executor_convTranspose_fp16_tiling1_cutHW_fp16out_filterL0], err=0x56060020` → **解码器的 ConvTranspose 核**；
`Run = 1443629064 (0x560c0808)`，无输出。PerfMode 0 / 2 / 3 / 4 都失败（17.3 / 14.4 / 7.8 / 6.8 s）；`.omc` 容器（`--target=omc`）同样失败。

两步等价改写（都在本目录，`--target=om`，FP32 权重）：

| 步骤 | 脚本 | 改了什么 | X90 上 Run |
|---|---|---|---|
| 0 | — | `lama_xe90.om`（含 ConvTranspose） | **失败** `0x56060020` (6.84 s) |
| 1 | `4_x90_convtranspose.py` | 3 个 ConvTranspose（stride 2 / k3 / pads 1 / output_padding 1）→ 4 个奇偶相位 Conv（1×1、1×2、2×1、2×2）+ Reshape/Concat 交织 | 8264–8380 ms（NPU:1 CPU:0） |
| 2 | `8_x90_pad_reflect_to_concat.py` | 75 个 reflect Pad（1 px）→ 连续 Slice + Concat | **2413–2420 ms**（NPU:1 CPU:0） |

`lama_x90.om` = 步骤 1 + 2：218,380,360 B，sha256 `cb9a118d050063fbe1b3026421e05e9e4f19d1b2559d9b51c31a4999f5271dad`。
ORT 等价（vs golden mean 0.000000 / max 0.0009）。**X90 精度与 XE90 版一致**：遮罩内 mean 0.5879、p99 5.792、max 235.919、434 个通道值 >10（231/36,710 像素，0.63%）、PSNR 43.70 dB；随机输入 cos 0.999999、NaN/Inf 0。
PerfMode 0/2/3/4 = 6345 / 5280 / 2748 / **2413** ms。

**为什么改完 CT 还是 8.38 s：X90 的 Pad 核非常慢。** 用随机张量直接量（同一台 X90，`om_run_perf`，PerfMode 4）：

| 算子（[1,C,96,96] → 98×98） | C=384 | C=192 | C=128 |
|---|---|---|---|
| Pad(reflect, 1 px) | **104.7 ms** | **45.8 ms** | **34.0 ms** |
| Relu | 2.35 | 1.72 | 2.73 |
| Add | 4.13 | 2.31 | 1.78 |

图里有 75 个 1 px reflect Pad（另 2 个 3 px 的初始 pad 未改，占比小），合计约 2.5–3 s；改成 slice+concat 后整图 8.38 s → 2.42 s。
（`lama_xe90.om` 去掉 Pad 后 X90 的精度从 mean 0.1676 变成 0.5879 —— 与 XE90 一致，按已接受的误差口径处理。）

**试过但没用的**：

- `5_x90_stride2_pads.py`：stride-2 Conv 去掉预 Pad、直接 pads=1 —— 仍 762 ms（原 759 ms），不是 pad 属性问题，且会破坏 reflect 边界（未用）。
- `6_x90_stride2_strided.py`：stride-2 Conv → 稠密 Conv + strided Slice —— X90 不支持 strided Slice（`executor_strided_slice_dcache` 0x56060020）。
- `7_x90_stride2_subsample.py`：同上但用 Reshape + 连续 Slice 取偶数位 —— 8936 ms（比不改还慢，未用）。
- DepthToSpace 交织（`CT_D2S=1`）：X90 上落 CPU 分区（NPU:4 CPU:3），7884 ms，未用；XE90 上倒是更快（1092 ms 对 1661 ms）。

**2026-12-29：输入端的两个 3 像素反射填充也改掉，2.41 s → 1.59–1.63 s。** 逐内核计时显示整图 2303 ms 里布局操作占 76.6%，其中 `executor_pad_dcache_fp16` 仍有 2 次、合计 708 ms——就是当时认为“占比小”而保留的两个输入端 3 像素反射填充（`[1,4,768,768]→774²` 的一次要 670 ms）。`8_x90_pad_reflect_to_concat.py` 改为支持任意对称的 H/W 填充宽度：p 像素的填充由每侧 p 个单行（或单列）切片按反射顺序拼接而成，不需要负步长。现在 77 个反射填充全部改写；主机 ORT 与 XE90 基础图相比 cos 1.000000、maxdiff 2.2e-4；X90 上 Run 1588–1631 ms，对 ORT 参考的偏差与此前发布的模型完全相同（同一输入下 cos 0.999742、meandiff 0.495，为既有的 fp16 误差）。新文件 218,406,137 B，sha256 `9C41A2E2…E86B661`。
应用内验证（X90 debug HAP + `skip_gpu_init` 降级模式，CDP `load_image(test_photo2.jpg)` → `invoke_generative_replace_with_mask_def`，矩形 320×220 @1280,800，`useFastInpaint:true`）：日志 `NPU mode: using CANN .om LaMa inpainting model (lama_x90.om)`，两次 `[lama] output stats` 均为 min 0 / max 255 / mean 98.6153 / nan 0；第 1 次（含加载）4.38 s，第 2 次 **1.99 s**（改写前按设备独立计时的差值推算约 2.7 s）。
**接入**：`LAMA_X90_OM_FILENAME = "lama_x90.om"`；`lama_session` 在 `device_takes_omc`（X90）时优先 `lama_x90.om`（PerfMode 4），失败再试旧的 `lama_fp32w.om`（默认 perf），再失败回退 ORT；XE90 仍 `lama_xe90.om`。
`build-ohos.ps1` `$releaseNpuModels` 与 `scripts/npu-models.manifest.json`（59 个文件）已含 `lama_x90.om`。
测试用例：`docs/testing/TEST_CASES.md` TC-AI-46；报告：`docs/testing/reports/TEST_REPORT_2026-12-26-lama-x90-npu.md`。

XE90 对照（同日逐内核计时，Run 831 ms）：77 个反射填充走的是 `executor_pad_mirror_5d`，合计 17.6 ms，不是问题；布局操作 47% 主要是 109 次 `concat_nd`（244 ms）。XE90 版不需要做填充改写。

**2026-12-29 下午：上采样、填充与 FFC 布局改写，1.60 s → 0.90 s，精度同时提高。** 这轮的逐内核计时纠正了上一段的归因：`executor_concat_w_5d` 83 次共 791 ms，其中约 711 ms 来自 3 个上采样处的 6 次列交织（步骤 1 的 `x90ct_*_catw*`：输入被重排成 `[C, H, W, 1]`，每次只搬运 1 个元素的小碎片，768² 一级两次各约 210 ms），而 77 个填充点的宽度拼接合计只有约 75 ms。三个等价改写把整图降到 **902–905 ms**，全部在 NPU 上运行（逐内核计时之和等于整图时间，设备日志没有 `not supported in npucl store`、没有 CPUCL 分区）。主机 ORT 与上一版相比 cos 1.000000、maxdiff 2.6e-4，只有求和顺序不同。`lama_x90.om` = 234,201,688 B，sha256 `ea834ecfed58d40340b2c3567b5aeaec2a419822f52a78ee2c1851cb05d97870`。

构建（输入是 XE90 流程里的 `lama_xe90.onnx`，即 `6_unshare_inits.py` 的输出）：

```bash
bash scripts/npu/lama_npu/build_x90.sh /path/to/lama_xe90.onnx /path/to/lama_x90.onnx   # 步骤 4 → 10 → 8 → 9 → 11，主机核对，编译成 .om
```

| 步骤 | 脚本 | 改了什么 | 整图 Run（PerfMode 4） |
|---|---|---|---|
| 10 | `10_x90_upsample.py`（`matmul` 模式） | 步长 2 的反卷积 = “列方向补零（0/1 矩阵乘）→ 偶数行、奇数行两个小卷积（1×3、2×3）→ 行拼接”。768² 一处单独运行 61 ms（原交织写法 458–476 ms） | 单独使用 1465 ms：矩阵乘前后的重排让编译器把 FFC 部分放到 ND 布局，填充点的列拼接变成 6–19 ms/次 |
| 9 | `9_x90_pad_w_to_matmul.py`（跳过第 77 处） | 填充点的列拼接 → 0/1 选择矩阵乘（ND 布局下每处约 2 ms）；同时把误差从 43.70 dB 降到 56.89 dB（见下） | 与步骤 10 合用 **902–905 ms** |
| 11 | `11_x90_ffc_concat_to_transpose.py` | FFC 块里 72 个沿宽度的拼接（`cat1` = 实部|虚部、`cat2` = ReLU 输出的两个通道半边，各约 3.3 ms）→ 产生相同内存布局的转置（纯数据搬动，矩阵乘的输入逐值不变） | 在下面的 DepthToSpace 版本上单独测量：1232 → 1064–1068 ms |

步骤 11 包含在上面的 902–905 ms 里。

**精度**（自然图像输入 `natural_input.py`，遮罩内 36,710 像素，相对 fp32 参考，与 `docs/npu/LAMA_XE90_ACCURACY_ACCEPTANCE.md` 同一口径）：

| 模型 | 遮罩内平均偏差 | p99 | 最大 | 任一通道 >10 的像素 | PSNR |
|---|---|---|---|---|---|
| 2026-12-29 上午的 `lama_x90.om`（已接受的口径） | 0.5879 | 5.792 | 235.9 | 231 | 43.70 dB |
| **现在的 `lama_x90.om`** | **0.1666** | **1.421** | **10.96** | **1** | **56.89 dB** |
| 应用原先的 CPU fp16 模型（记录值） | 0.16 | 1.8 | 9.6 | 0 | — |

误差减小的来源是步骤 9：只对前一半 FFC 填充点（第 2–39 处）使用矩阵乘就得到 56.90 dB；只改第 1 处、只把拼接顺序改成“先宽后高”、或在填充与卷积之间插入乘 1，都仍是 43.70 dB。两种填充写法在独立小模型里都是精确的——包括取真实激活值和真实卷积权重、后面接同一个卷积的情形——所以误差在编译后的整图里如何产生尚未定位。XE90 的 `lama_xe90.om`（使用 Pad 核）仍是 43.70 dB，本轮没有改动。

**试过但没有采用的**：

- `10_x90_upsample.py` 的 `d2s` 模式（4 个相位卷积 + 通道拼接 + DepthToSpace）：DepthToSpace 不在 X90 的 NPU 算子库里，落到 CPU（3 个子模型约 277 ms）；配合步骤 11 整图 1064–1068 ms，输出与旧模型逐字节相同。`CT_D2S=1` 当初落在 CPU 分区（7884 ms）也是这个原因。
- 步骤 9 单独使用（上采样不变）：填充点的拼接本来只要约 1 ms，换成矩阵乘反而更慢（1715 ms 对 1620 ms）；最后一处（最大的一处）改写后整图运行失败 `0x560C0808`，所以构建时跳过第 77 处。
- 5 维的行交织（`Unsqueeze` + `Concat(axis=3)`）：X90 上运行失败。
- 步骤 11 的其它写法：把卷积输出通道交错排列后转置（1061 ms，没有差别）；保留拼接、把矩阵乘写成 4 维形式（1121–1136 ms，更慢）；把常量矩阵拆成两半分别相乘再相加（`x@W[:k] + y@W[k:]`，精度不变，在 DepthToSpace 版本上 1033–1054 ms，比转置写法快约 20 ms；最终组合里没有比较）。
- 第一个卷积（4 通道输入，37 ms）和最后一个卷积（3 通道输出，12.6 ms）把通道补零到 8/16/32：单独计时没有变快。

剩余开销（901 ms）：卷积 427 ms（其中 36 个 3×3 卷积 205 ms，约 4.3 TFLOPS，接近峰值）、矩阵乘 243 ms（含填充与上采样用的矩阵乘）、布局操作 198 ms（转置 72、格式转换 73、拼接 47）、逐元素 33 ms。

**XE90（同日）：`lama_xe90.om` 0.84 s → 0.66 s，输出逐字节相同。** 步骤 11 对 XE90 的图同样适用（主机逐位一致；X90 上为它写的说明同样有效）：XE90 `7QB0126509000017` 上 Run 834–837 ms → **663–665 ms**，两组输出逐字节相同，设备日志没有 rollback、`not supported in npucl store` 或 CPUCL 分区。`lama_xe90.om` = 217,984,786 B，sha256 `abd72cc1e2a7fe08d7e1c075dc9946d05b91286d981d2e93cd96ad10d7f52fcc`（旧版 218,043,830 B，sha `1605ec9c…`）。

步骤 8 + 9（填充改成选择矩阵乘）在 XE90 上也能运行，并把误差同样降到 56.89 dB（遮罩内 mean 0.1666、p99 1.421、max 10.958、1 个像素 >10），但比只做步骤 11 慢：**767 ms**。也就是说 XE90 上有三个选择，精度与速度不能同时得到，待用户决定：

| XE90 模型 | Run | 遮罩内 PSNR |
|---|---|---|
| 2026-12-26 的 `lama_xe90.om` | 834–837 ms | 43.70 dB |
| **现在的 `lama_xe90.om`（步骤 11）** | **663–665 ms** | 43.70 dB（已接受的口径） |
| 步骤 11 + 8 + 9（`8_x90_pad_reflect_to_concat.py` → `9_x90_pad_w_to_matmul.py … 77`） | 767 ms | 56.89 dB |
