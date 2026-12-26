# Shake Reduction（FFTformer）在 X90 上的 NPU 适配 —— 进行中（2026-12-26）

**现状：X90 上编译通过、设备能跑（Run=0），但数值错（输出 vs golden cos 0.012），耗时 9.2 s ≈ CPU 9.39 s。未接入应用，X90 仍走 ONNX Runtime。**

XE90 的适配在 `../shake_xe90/`（`shake_reduction_npu.om`，9.4 s/块，1.45× CPU，已接入）。

## 基线

- 早先的 X90 结果：把 XE90 改写后的图编译给 X90，还剩 136 个节点放不上 NPU（82 个 `LayerNorm`、54 个增益 `Mul`）。
- 直接拿 XE90 的 `shake_reduction_npu.om` 在 X90 上跑：`Run=0`，33.3 s，但 hilog `CPUCL cpu_runtime: 33275790us` → **整图 CPU**，不可用。
- X90 CPU 基线：每块 384² ≈ 9.39 s（ORT 4 线程）。

## X90 npucl store 算子探针（`probe90/`、`probe90b/`，tiny ONNX + OMG target omc）

| 算子 / 形状 | X90 |
|---|---|
| `ReduceMean` axes=[1]（4D [1,C,H,W]） | ❌（模型里 220 个） |
| `ReduceMean` 最后一维（axes=[3]） | ✅ |
| `Mul` 中间维广播 [288,2304,80]×[288,1,80] | ❌（模型里 54 个） |
| `Mul` 前导维广播 [288,2304,80]×[1,1,80]、同形 | ✅ |
| `Sub` 前导维广播 [1,C,H,W]−[1,1,H,W] | ✅ |
| `Sub` 尾部维广播 [1,H,W,C]−[1,H,W,1] | ❌（尝试 1 里出现） |
| `Sqrt` 4D、`Div`、`Reshape`、`Tile` | ✅ |
| `MatMul` [1,C]×[C,H·W]（M=1） | ❌（`CheckBatchMatMulCubeSupport failed`） |
| `LayerNormalization` | ❌（82 个，来自 XE90 的 3_layernorm 版本） |
| `RmsNorm`（编译器把 NHWC 手写 LN 融合出来） | ❌ |

## 三次改写尝试（都以 `shake_fix_sim.onnx` 为起点，ORT 等价 cos 1.00000000 / maxdiff 5e-6）

1. `1_x90_rewrite.py`：把 110 个手写 LN 链改成 NHWC（转置后通道在最后，ReduceMean 用 axis=3），保留手写链；54 个增益 `Mul` 用 `Tile(gain → [288,2304,80])` 展开。
   → 编译：**386 unsupported**（Sub 220、RmsNorm 110、ReduceMean 56）：OMG 把 NHWC 手写 LN 融合成 `RmsNorm`（X90 不支持），尾部广播 Sub 也不支持。
2. `2_x90_matmul_mean.py`：保留 NCHW；把两个 `ReduceMean(axes=[1])` 改成 `MatMul(ones[1,C]/C, Reshape(x,[C,H·W]))`，增益用 `Tile`。
   → 编译：**440 MatMul + 220 Sqrt unsupported**：2D MatMul 的 M=1 过不了 X90 的 cube 检查（`batchmatmul_cube_check_support.cc IsSupport(134)::CheckBatchMatMulCubeSupport failed`）。
3. `3_x90_conv_mean.py`：NCHW；两个 `ReduceMean` 改成 **1×1 Conv（C→1，权重全 1/C）** 直接把通道均值做成 [1,1,H,W]；增益 `Tile` 会被 OMG constant-folding 成 54 个 212 MB 常量（保存阶段 `large_memory_cpp` 失败），改成 **Transpose(1,0,2) → 前导维广播 Mul → Transpose 回来**。
   → 编译：**omg rc=0，`partition type NPU:1, CPU:0`，0 unsupported，.omc 67,397,166 B**。
   → 设备：`Run=0`，**9216 ms**，输出与 golden **cos 0.0121**、maxdiff 28207 → **数值错**。

## 下一步

- 定位数值错：单独把一个 LN 块（输入 → LN 输出）做成 micro 在 X90 上对拍，区分是 `Conv` 均值、还是 NCHW 手写 LN 链在 X90 上算错
  （XE90 上同类手写 LN 整图算错，cos 0.008，后来换成 `LayerNormalization` 算子才好）。
- 若手写 LN 链在 X90 上本身不可信，要找 X90 store 支持的正确归一化写法（`LayerNormalization`/`RmsNorm` 都不支持）。
- 速度：9.2 s ≈ CPU 9.39 s，即使数值修好也还需要降开销（大量 Transpose/Reshape/Conv 均值）。
- 尚未改 app 代码 / 没打包；X90 仍用 ORT。

## 脚本

| 文件 | 用途 |
|---|---|
| `1_x90_rewrite.py` | 尝试 1：NHWC 手写 LN + Tile 增益（编译 386 unsupported） |
| `2_x90_matmul_mean.py` | 尝试 2：MatMul 均值 + Tile 增益（440 MatMul unsupported） |
| `3_x90_conv_mean.py` | 尝试 3：1×1 Conv 均值 + Transpose 增益（编译通过，设备数值错） |

工作目录：`/home/w/cann92/work/shake/`（`shake_fix_sim.onnx` 为起点；产物 `shake_x90_cm.omc`）。
探针与编译日志同目录（`probe90/`、`probe90b/`、`shake_x90_cm.log`），不入库。
