# Shake Reduction（FFTformer）NPU 可行性探针

> 2026-12-26 更新：XE90 上的适配已推进到「能在 NPU 上运行、精度待解决」，见 `../shake_xe90/README.md`。本目录是最初的探针。

## 结论（2026-12-26）

**保持 CPU 运行。** 这个模型在 NPU 上没有可行的收益路径：

| 探针 | 结果 |
|---|---|
| 原始导出（5632 节点）编译 | 1756 个算子不被支持，分区数超过 9 个，整图回退 CPU |
| onnxsim 简化后（3099 节点）编译 | 编译成功，但仍有 **824 个节点不被支持**，整图回退 CPU |
| 不支持节点的构成 | 注意力和 FFT 模块里的 `Permute`（如 `/decoder_level1/*/attn/Transpose`、`ffn/Transpose`）、`Reshape`、`ReduceMean`、`Sqrt` 等 |
| 手写的 LayerNorm | 110 处（`ReduceMean → Sub → Mul → ReduceMean → Add → Sqrt → …`），`shake_ln.py` 的匹配规则没有识别出它们使用的具体写法，一处也没有替换 |

即使把 LayerNorm 全部换成芯片支持的 `LayerNormalization` 算子，剩下的大头是注意力与 FFT 模块里的转置和重排，
需要整体改写成 4 维形式（约 700 个节点）。ModelCapsule 的结论（`docs/KirinX90/nnrt.md` §5）是：逐元素、小算子密集的图留在 CPU 更快，
因为每个算子约 0.5 ms 的调度开销会抵消 NPU 的算力优势。FFTformer 的频域变换主要靠大量的逐元素运算和小矩阵乘，正属于这一类。

设备 CPU 基线：X90 每块（384×384）9.4 秒，XE90 13.7 秒。一张 2400 万像素的照片按半分辨率分块，约需 70 块。

## 脚本

| 脚本 | 用途 |
|---|---|
| `shake_ln.py` | 简化模型，并尝试把手写 LayerNorm 合并成 `LayerNormalization`（目前匹配数为 0，只用于统计） |
| `shake_probe.sh` | 一键：简化 → ORT 等价性检查 → OMG 编译 → 未支持节点清单 |

模型：`npu-models/onnx/fftformer_realblur_j_rapidraw.onnx`；工作目录 `/home/w/cann92/work/shake/`（不入库）。
