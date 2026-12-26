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

## round 21（2026-12-26）：数值错 bisect —— 碎片都对、合进前缀就错

目标：定位 `shake_x90_cm.omc`（尝试 3）数值错（vs golden cos 0.0121）。

**小块 micro（从 `shake_x90_cm.onnx` 抽，golden/随机输入，X90 上跑）全部正确：**

| micro | cos | 备注 |
|---|---|---|
| block0 norm2 的 Conv-mean LN 链（节点 5–14） | 0.999999 | maxdiff 0.0057 |
| Erf（[1,16,64,64]） | 1.000000 | |
| 增益广播 Transpose→Mul→Transpose（[288,2304,80]） | 1.000000 | maxdiff 0.0012 |
| reshape/transpose 链（节点 54–58：→[288,2304,64]） | 1.000000 | |
| MatMul（节点 59：[288,2304,64]×[64,80]） | 1.000000 | |
| 小上下文 节点 53–59（norm2 → project_in Conv → 链 → mm1） | 1.000000 | maxdiff 0.0064 |

**整图前缀（golden `input.bin`，逐段截断到某节点输出）：**

| 截断到 | cos | 备注 |
|---|---|---|
| patch_embed（node 4） | 1.000000 | |
| block0 结束（tk_b0） | 0.999999 | |
| block1 norm2（u_n2, node 52） | 0.999999 | |
| block1 project_in Conv（u_pi, node 53） | 0.999999 | |
| **block1 ffn mm1（u_mm1, node 59）** | **−0.0033** | **第一处错**（−91..83，未饱和） |
| block1 ffn mm2（u_mm2, node 63） | 0.058 | −7624..9360 |
| … block1 结束（tk_b1） | 0.181 | 输出饱和 ±65504（91.7 万个） |
| 整图（shake_x90_cm） | 0.0121 | |

→ 错在 block1 FFN 的 `project_in → reshape×4 → MatMul(mm1)`；但把它连同 norm2、conv 单独切成 node 53–59 的小图又**正确** →
**上下文相关**（和 OSOR 的 `instancenorm_mul_add` 融合 bug 同类）。

- 已按 skill 要求用 `unshare_inits.py` 拆共用 initializer（54 次共用的 `encoder_level1.0.ffn.inv80` / `Mul_1_fwd_t`、56 次 `decoder_level3.0.attn.forward_re/im` 等，共 1805 处）：
  ORT 仍与 golden 一致（cos 1.00000000），但 X90 输出仍 **cos 0.0121** → **共用权重不是这次的原因**。
- 对比编译日志：错的前缀 `u_mm1.log` 出现 `gelu_erf_fusion_pass success`、`slice_gelu_mul_fusion_pass`、`permute_matmul_fusion_pass`，
  而正确的小上下文 `mm_ctx.log` 里没有 → 疑另一条 OMG 融合 pass 算错。
- 性能现状：**9.21 s ≈ X90 CPU 9.39 s（1.0×）** → 即使数值修好也没有收益。**结论：X90 保持 CPU，不再投入**（XE90 已有 `shake_reduction_npu.om`）。

脚本：`tmp` 里的 `shake_ln_micro_mk.py`、`shake_erf_gain_mk.py`、`shake_x90_prefix_mk.py`、`shake_b1_cp_mk.py`、`shake_mm_micro_mk.py`、`shake_mm_ctx_mk.py`（已复制到本目录）。

