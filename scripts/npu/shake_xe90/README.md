# Shake Reduction（FFTformer）在 XE90 NPU 上的适配（2026-12-26）

目标：让防抖修复模型在 XE90 的 NPU 上运行，取代 CPU（XE90 上 ONNX Runtime 每块 384² 约 13.7 秒）。

**现状：模型已经能在 NPU 上完整运行（不再回退到 CPU），每块约 9.4 秒，比 CPU 快约 1.45 倍；
但输出与参考结果有明显偏差（自然图像块：余弦相似度 0.993–0.9996，PSNR 28–36 dB），还不能接入应用。**

## 流程

```bash
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/shake_xe90
D=/home/w/cann92/work/shake; mkdir -p $D/fix && cd $D
cp /mnt/c/workspace/LightRaw/npu-models/onnx/fftformer_realblur_j_rapidraw.onnx shake.onnx
$PY $S/1_fix.py shake.onnx shake_fix.onnx fix          # ① FFN 重写 + 5 维转置改 4 维
$PY -c "import sys,onnx,onnxsim; sys.setrecursionlimit(200000); m,_=onnxsim.simplify(onnx.load('shake_fix.onnx')); onnx.save(m,'shake_fix_sim.onnx')"
$PY $S/3_layernorm.py shake_fix_sim.onnx shake_4d.onnx fix   # ③ 手写 LayerNorm 改成 LayerNormalization 算子
bash /mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh $D/shake_4d.onnx shake_4d om
```

| 脚本 | 作用 | 为什么 |
|---|---|---|
| `1_fix.py` | 每个 FFN 块里的 `fwd80 * (gain * scalar)`（两个操作数都要广播的乘法）连同后面两个矩阵乘，改写成 `scalar * (((x @ fwd80) * gain) @ inv80)`；5 维转置 `[0,1,3,2,4]` 改成「形状重排 → 4 维转置 → 形状重排」 | XE90 设备编译器不支持双向广播的乘法；5 维张量的重排和转置会被放到主机上执行 |
| onnxsim | 折叠运行时计算切片边界的 `Shape/Gather/Div` 链，并把重排链里剩余的 5 维张量合并掉 | 这些主机端的小算子会把计算图切成很多段 |
| `3_layernorm.py` | 110 处手写的 LayerNorm（沿通道轴的 ReduceMean 链）改成 `Transpose → LayerNormalization → Transpose` | 整图 `.om` 里手写 LayerNorm 算错（改之前输出与参考的余弦相似度只有 0.008） |
| `2_ffn_4d.py` | 把 FFN 的分窗重排全部改成 4 维（把位置顺序的置换吸收进 FFN 的常量矩阵） | 在本流程里用不到：onnxsim 已经把 5 维张量合并掉了；保留作备选 |
| `natural_input.py` | 从一张图片生成 4 个 384² 的自然图像测试块和 ORT 参考输出 | 应用输入的是 [0, 1] 范围内做过伽马编码的像素；用随机噪声或 [-1, 1] 输入测不出问题 |

注意 `1_fix.py` 必须在 onnxsim **之前**运行：如果先简化，onnxsim 会把 FFN 里逐窗口的常量折叠成一个巨大的常量（模型从 74 MB 涨到 895 MB）。

## 设备上的检查方法

判断模型是否真的在 NPU 上运行，不能只看耗时，要在设备日志里找这一行：

```
partitioner_strategy.cpp ToPartitionerList: "Partition of type: NPUCL is more than 9, will rollback to CPU"
```

出现它就说明整个模型被回退到 CPU 了。日志缓冲区很小，一次 30 秒的运行会把这一行冲掉，所以要先 `hilog -G 64M`，运行后立刻把日志存到文件里再查找（`scripts/npu/device/rollback_sweep.sh`）。被设备标记为不支持的节点在日志里是 `check support succ[0]`。

## 结果

| 版本 | 设备日志 | 每块耗时 | 与参考相比 |
|---|---|---|---|
| 原始模型 `.om` | 回退到 CPU；54 个 Mul、17 个 Reshape、8 个 Permute 不支持 | 30.8 秒 | — |
| ① + onnxsim | 回退到 CPU；117 个 Reshape 不支持 | 35.5 秒 | — |
| ① + onnxsim + ③ | **不回退，无不支持节点** | 8.7–9.5 秒 | 随机输入：cos 0.9993；自然图像块：cos 0.993–0.9996，PSNR 28–36 dB |

CPU 基线（XE90，ONNX Runtime 4 线程）：每块 13.7 秒。

## 未解决：精度

- 按阶段探测（`scripts/npu/device/omg_probe_om.sh`、`probe_ref2.py`、`probe_cmp.sh`）：编码器各级的输出都与参考一致（cos ≥ 0.999998），
  **第一个明显偏差出现在第一个解码器块** `decoder_level3.0`（cos 0.9925，平均偏差 85，数值范围 ±3500）。解码器块比编码器块多了注意力部分。
- 解码器块内部的探测不可靠：把块内的张量暴露成输出后，该块的 LayerNorm 输出本身就是错的（cos 0.18），
  最终输出的偏差也变得比不探测时大得多，所以不能用这种探测方法定位到具体算子。
- 待查的算子：注意力里的 4 维批量矩阵乘 `[1,384,144,40]`、两个大张量相乘的 `Mul_3`（数值到 ±5800）、`Erf`。
- 下一步可以尝试的做法：把注意力里的矩阵乘改成三维等批次的形式（SAM 的相对位置乘法就是这样解决的）；
  或者把数值很大的残差流缩放到 fp16 的舒适范围再送进注意力。

在精度问题解决之前，防抖修复继续使用 CPU。
