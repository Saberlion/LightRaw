# LaMa 快速擦除：XE90 NPU 适配（2026-12-26）

背景：应用里的 `lama_fp32w.om` 在 X90 和 XE90 上都被设备回退到 CPU 执行（见 `docs/npu/NPU_ROUTING_TABLE.md`）。
产生那个 `.om` 的改写脚本在 2026-12-25 的清理中丢失，这里从应用使用的 `lama_fp16.onnx` 重新开始。

**结果：XE90 上整图 `.om` 在 NPU 上运行约 0.84 秒（ONNX Runtime 4 线程 10.8 秒，快 12.9 倍），随机输入上输出与参考一致；
但自然图像的修复区域里有少量像素偏差明显（见「精度」一节），所以还没有接入应用，是否启用需要你来决定。**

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

## 精度：还没有解决

- 应用现在用的 CPU 模型（fp16 权重）与同一参考相比：遮罩内平均绝对偏差 0.16，最大 9.6，没有偏差超过 10 的像素。NPU 的偏差比它大。
- 原因是 NPU 用 fp16 计算和保存中间结果：
  - 频域变换的输出 Y 是 ±5 的小数，由 ±100 的中间量相减得到（逆 FFT 固有的抵消）。中间量用 fp16 保存带来的 0.05 左右的误差，会直接变成 Y 的误差。
  - 最后一个 7×7 卷积的输出（sigmoid 之前的值）在参考里达到 92748，超过 fp16 的上限；输出接近中间调的像素依赖大数相消，fp16 下误差被放大。
- 第 ③ 步的缩小把偏差大于 50 的像素从 49 个减少到 1 个，但无法消除上面的抵消误差：整体缩放不改变相对误差。
- 可能的方向：把最后一个卷积的输入特征和权重拆成数值相近的几组分别计算再相加（减少相消），或者把频域变换里相减的两项在设备上用 fp32 累加——都需要实验。

在精度问题解决之前，LaMa 继续使用 CPU。模型文件（218 MB）没有打进安装包。

## X90

X90 上不做：之前测得 NPU 版本（5.17 秒）与 CPU 回退（5.08 秒）耗时相同；这里的 `.om` 在 X90 上不能使用。
