# Shake Reduction（FFTformer）在 XE90 NPU 上的适配（2026-12-26）

目标：让防抖修复模型在 XE90 的 NPU 上运行，取代 CPU（XE90 上 ONNX Runtime 每块 384² 约 13.7 秒）。

**结果：模型在 XE90 的 NPU 上运行并通过 golden——每块 9.4 秒，比 CPU 快 1.45 倍；输出与参考相比余弦相似度 ≥ 0.999999。**
**2026-12-28 更新：LayerNorm 改用按形状选择的写法后每块 8.9 秒（见文末），数值不变。**
**2026-12-29 更新：去掉 FFN 和注意力块里的 8×8 小矩阵转置（权重按相同顺序重排）后每块 4.33 秒，golden 不变（见文末）。**
已接入应用（`shake_reduction_npu.om`，仅 XE90；X90 继续用 ONNX Runtime）。应用内的验证还没做，因为 v1.7.4 目前在两台设备上启动时崩溃。
测试记录：`docs/testing/reports/TEST_REPORT_2026-12-26-shake-xe90-npu.md`（TC-AI-44）。

## 流程

```bash
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/shake_xe90
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
D=/home/w/cann92/work/shake; mkdir -p $D/fix && cd $D
cp /mnt/c/workspace/LightRaw/npu-models/onnx/fftformer_realblur_j_rapidraw.onnx shake.onnx
$PY $S/1_fix.py shake.onnx shake_fix.onnx fix          # ① FFN 重写 + 5 维转置改 4 维（顺带生成固定输入和参考输出）
$PY -c "import sys,onnx,onnxsim; sys.setrecursionlimit(200000); m,_=onnxsim.simplify(onnx.load('shake_fix.onnx')); onnx.save(m,'shake_fix_sim.onnx')"
$PY $S/3_layernorm.py shake_fix_sim.onnx shake_4d.onnx fix --3d-shapes 192x96   # ③ 手写 LayerNorm 改成 LayerNormalization 算子
$PY $E/6_unshare_inits.py shake_4d.onnx shake_np.onnx        # ④ 每个使用点一份独立的权重副本
$PY $S/5_ffn_block_transpose.py shake_np.onnx shake_np_ffn.onnx   # ⑤ 去掉 FFN 的 8×8 块转置（见文末）
bash $E/4_omg_compile.sh $D/shake_np_ffn.onnx shake_np om     #    编译成 .om（FP32 权重）
cp shake_np.om /mnt/c/workspace/LightRaw/src-tauri/libs/ohos/models/shake_reduction_npu.om
```

改过模型后要重新生成清单：`powershell -File scripts\npu-models-manifest.ps1 -Write`。

| 步骤 | 作用 | 为什么 |
|---|---|---|
| ① `1_fix.py` | 每个 FFN 块里的 `fwd80 * (gain * scalar)`（两个操作数都要广播的乘法）连同后面两个矩阵乘，改写成 `scalar * (((x @ fwd80) * gain) @ inv80)`；5 维转置 `[0,1,3,2,4]` 改成「形状重排 → 4 维转置 → 形状重排」 | XE90 设备编译器不支持双向广播的乘法；带 5 维张量的重排和转置会被放到主机上执行 |
| ② onnxsim | 折叠运行时计算切片边界的 `Shape/Gather/Div` 链，并把重排链里剩下的 5 维张量合并掉 | 这些主机端的小算子会把计算图切成很多段 |
| ③ `3_layernorm.py` | 110 处手写的 LayerNorm（沿通道轴的 ReduceMean 链）改成 `Transpose → LayerNormalization → Transpose`；`--3d-shapes 192x96` 让 `[1,192,96,96]` 的 36 处改用 `Reshape → Transpose → LayerNormalization → Transpose → Reshape` | 整图 `.om` 里手写 LayerNorm 算错：改之前输出与参考的余弦相似度只有 0.008（2026-12-28 复查：拆开共用权重后仍然算错）。三维写法只对这一种形状更快，见文末 |
| ④ `6_unshare_inits.py` | 被多个节点共用的常量，每个使用点各给一份副本（共 1585 处） | **精度问题的根因**：同一个权重被两个矩阵乘共用时，设备上第二个使用点的结果算错。见下文 |
| ⑤ `5_ffn_block_transpose.py` | 110 个块（FFN 与注意力的两条分支）里 `[N,8,8]` 上的转置和回程的 `[N,8,d]` 转置删掉，块内所有 `[64,k]` 权重的行、`[k,64]` 权重的列按 `(y,x)→(x,y)` 重排 | 这些小矩阵转置落在按单行循环的慢内核上；token 的 64 个位置以哪种顺序送入矩阵乘只决定权重怎么排。见文末 |
| `2_ffn_4d.py` | 把 FFN 的分窗重排全部改成 4 维（把位置顺序的置换吸收进 FFN 的常量矩阵） | 本流程用不到：onnxsim 已经把 5 维张量合并掉了；保留作备选 |
| `natural_input.py`、`attn_micro.py`、`dump_nodes.py` | 生成自然图像测试块和参考输出；生成注意力部分各算子的小测试模型；按名字前缀打印节点 | 测试与诊断工具 |

两个顺序上的注意点：

- ① 必须在 onnxsim **之前**运行。如果先简化，onnxsim 会把 FFN 里逐窗口的常量折叠成一个巨大的常量，模型从 74 MB 涨到 895 MB。
- ④ 必须在最后做。共用的常量包括注意力里的 `forward_re`、`forward_im`（各被两个矩阵乘使用）。

## 精度问题的定位过程

1. ① + ③ 之后模型不再回退，但自然图像块上的输出偏差明显（余弦相似度 0.993–0.9996）。
2. 按阶段探测：编码器各级输出都与参考一致（≥ 0.999998），第一个明显偏差在第一个解码器块 `decoder_level3.0`。
3. 在整图里探测解码器块内部的张量会改变计算结果（块内的 LayerNorm 输出本身就是错的），不能用来定位。
   改为把 `decoder_level3.0` 的注意力部分单独取出成一个模型（`attn_micro.py` 的 `block`），用它在整图里的真实输入来跑：块输出余弦相似度 0.9337，复现了问题。
4. 在这个小模型里逐步探测：到 `Reshape_3` 为止都正确，`MatMul_2 = Reshape_3 · forward_re` 开始出错；而使用同一个 `forward_re` 的第一个矩阵乘 `MatMul` 是对的。
5. 给每个使用点一份独立的权重副本后，块输出余弦相似度 1.000000；整图做同样处理后全部 golden 通过。

单算子的小测试（`mm3d`、`mm4d`、`mulbig`、`window`）在设备上都精确，说明问题不在算子本身，而在共用权重。

## 设备上的检查方法

判断模型是否真的在 NPU 上运行，不能只看耗时，要在设备日志里找这一行：

```
partitioner_strategy.cpp ToPartitionerList: "Partition of type: NPUCL is more than 9, will rollback to CPU"
```

出现它就说明整个模型被回退到 CPU 了。日志缓冲区很小，一次 30 秒的运行会把这一行冲掉，所以要先 `hilog -G 64M`，运行后立刻把日志存到文件里再查找（`scripts/npu/device/rollback_sweep.sh`）。被设备标记为不支持的节点在日志里是 `check support succ[0]`。

中间张量的探测工具：`scripts/npu/device/omg_probe_om.sh`（带额外输出编译成 `.om`）、`probe_ref2.py`（ONNX Runtime 参考值）、`probe_cmp.sh`（逐项比对）。探测整图里靠后的张量会改变设备上的计算结果，优先把出问题的那一块单独取出来测。

## 结果

| 版本 | 设备日志 | 每块耗时 | 与参考相比（自然图像块） |
|---|---|---|---|
| 原始模型 `.om` | 回退到 CPU；54 个 Mul、17 个 Reshape、8 个 Permute 不支持 | 30.8 秒 | — |
| ① + ② | 回退到 CPU；117 个 Reshape 不支持 | 35.5 秒 | — |
| ① + ② + ③ | 在 NPU 上运行，不回退 | 8.7–9.5 秒 | 余弦相似度 0.993–0.9996，PSNR 28–36 dB |
| ① + ② + ③ + ④（`shake_reduction_npu.om`） | 在 NPU 上运行，不回退、无不支持节点 | 9.42–9.47 秒 | 余弦相似度 ≥ 0.999999，平均绝对偏差 ≤ 0.00022，PSNR 67–73 dB，NaN/Inf 0 |

CPU 基线（XE90，ONNX Runtime 4 线程）：每块 13.7 秒。

## X90

在 X90 上试过三种写法，都不可行：

| 写法 | X90 编译器报告放到 NPU 上的节点 |
|---|---|
| 用 LayerNormalization 算子（即 XE90 的版本） | 136 个（82 个 LayerNorm、54 个增益乘法） |
| 保留手写的 LayerNorm 链，增益乘法改成 4 维广播（`4_x90_gain.py`，与原模型等价） | 302 个（ReduceMean、Sqrt、Mul 等） |
| 同一个 `.om` 文件直接放到 X90 上 | 能运行，但一块要 96 秒 |

也就是说 X90 的编译器既没有这些形状的 LayerNormalization 核，也没有手写链里各步的核（X90 上其他模型的归一化用的是自定义计算核）。要做 X90 版本需要写自定义核并走宿主链，工程量大，没有继续。X90 的 CPU 本身比 XE90 快（一块 9.4 秒），继续用 ONNX Runtime。

## 2026-12-28：按内核分析后的调整

用运行时的逐内核分析（`om_run_perf` 设置 `OM_PROFILE_DIR`，用 `scripts/npu/device/hiai_prof_summary.py` 解码）检查 2026-12-26 的模型：每块 9.4 秒里布局转换占 74%，注意力矩阵乘只占 4%。其中最慢的是 110 次 LayerNorm 之前的转置，平均每次 36 毫秒，合计约 4.0 秒。

对模型里全部 6 种 LayerNorm 张量形状，分别测量了三种等价写法的一次 LayerNorm 往返（`permute_micro.py`，单位毫秒）：

| 通道×边长 | 数量 | 四维转置（原写法） | 先重排成三维 | 先重排成二维 |
|---|---|---|---|---|
| 192×96 | 36 | 17.6–18.1 | 3.7–4.1 | 3.6–4.3 |
| 48×384 | 26 | 10.4–10.5 | 34–39 | 33–34 |
| 96×192 | 18 | 4.3 | 9.6–9.8 | 9.6–12.7 |
| 384×96 | 12 | 6.5–7.4 | 7.1–7.5 | 7.0–7.2 |
| 96×384 | 11 | 15.3–15.6 | 43–45 | 41–43 |
| 192×192 | 7 | 7.7–7.8 | 15–15.4 | 15–16 |

只有 192×96 换写法有收益，所以 `3_layernorm.py` 用 `--3d-shapes 192x96` 只对这 36 处使用三维写法。整图实测（4 个自然图像块，与原模型交错运行）：

| 模型 | 每块耗时 | 对参考的余弦 |
|---|---|---|
| 原写法 | 9351–9408 ms | 0.9999994–0.9999998 |
| 192×96 用三维写法（采用） | 8910–8946 ms | 0.9999994–0.9999998 |
| 全部用三维写法 | 9580–9602 ms | 同上 |

其它两项尝试：

- 保留手写 LayerNorm、只拆开共用权重：主机上数值正确，但设备上的输出是错的（余弦约 −0.03）。第 ③ 步的改写仍然必要。
- 让输入先经过卷积、再被两处使用的更接近真实结构的微基准（`block_micro.py`）显示，残差加法和卷积输出后的布局转换会让同一个 LayerNorm 块再慢 3–25 毫秒。完整模型里这些块的耗时仍高于微基准，其余的差距还没有定位到。

另一个试过但更慢的办法（`ln_matmul_micro.py`）：不转置，把特征图看成 `[C, N]` 矩阵，
用与全 1 向量的矩阵乘求跨通道的均值和平方均值，再做沿行、沿列的广播运算。
它在主机上与 LayerNormalization 算子一致，但设备上慢得多：
48×384 的形状一次要 88 毫秒（转置写法约 10 毫秒），96×384 要 109 毫秒（转置写法约 15 毫秒）。
原因是它要在整张特征图上做约 9 次逐元素运算和两次矩阵归约。

要继续缩短这个模型的时间，需要把 LayerNorm 融合进卷积使用的五维布局，属于更大的改动。

## 2026-12-29：去掉 FFN 和注意力块的 8×8 小矩阵转置

对 2026-12-28 的版本重新做逐内核分析（`hiai_prof_summary.py`，新增 `hiai_prof_seq.py` 可按顺序打印内核）：
`executor_permute_single_row_loop_twobyte` 357 次共 5755 ms，占 64.8%。按顺序看，LayerNorm 前后的转置并不慢
（第一层每块 1.2 + 0.6 ms）；慢的是把特征图切成 8×8 块的 FFN 和注意力块：先做一次 4 维转置（11.9 ms），
再对 530 万个 `[8,8]` 小矩阵做转置（**96.9 ms**），回程还有 7.0 + 18.4 ms，而 FFN 的两次矩阵乘本身只有 14 ms。
模型里这样的块共 110 个（FFN 54 个，注意力 56 个，注意力有实部、虚部两条 token 分支）。

token 的 64 个位置以 `(y,x)` 还是 `(x,y)` 的顺序送入 `fwd80`，只决定权重各行乘的是哪个位置。所以：

- 删掉前向的 `[N,8,8]` 转置和回程的 `[N,8,d]` 转置，直接重排成 `[B,M,64]` / `[B,d,8d,8]`；
- 块内所有 `[64,k]` 权重的行、`[k,64]` 权重的列按同一规则 `(y,x)→(x,y)` 重排（每个权重只重排一次）；
- 主机 ORT 与改写前相比 cos 1.000000、maxdiff 8e-6。

Xe90 实测（4 个自然图像块，与原模型交错运行）：

| 模型 | 每块耗时 | 对 golden 的余弦 | 平均绝对偏差 |
|---|---:|---|---:|
| 2026-12-28 版本 | 8886–8926 ms | 0.9999994–0.9999998 | ≤ 0.000227 |
| 只改第一层 FFN 的 30 个块 | 6442–6469 ms | 0.9999994–0.9999998 | ≤ 0.000234 |
| 改写全部 110 个块（采用） | **4327–4337 ms** | 0.9999994–0.9999998 | ≤ 0.000232 |

新模型文件 77,905,559 B，sha256 `2EFE9228…3E7CAED`。应用里的模型文件已替换并推送到 XE90 的应用目录。应用内已验证（X90 之外的 XE90 debug HAP + `skip_gpu_init` 降级模式）：用 CDP `import_files`（目标目录必须是应用图库根，如 `/storage/Users/currentUser/Download`，文件名模板用 `{original_filename}`）导入测试照片 → `library_rescan` → `apply_adjustments_to_paths`（`shakeReductionEnabled:true`）→ `queue_ai_jobs`；日志出现 `NPU mode: using CANN .om Shake Reduction model.`、`[tile:om] first NPU tile output stats: 442368 values, min -0.2000, max 0.7432, mean 0.1046`，12 块共 52.1 s，即 **4343 ms/块**（2026-12-26 版本为 9448 ms/块）。日志里这段的标签是 `[upscale-tile:ort]` / `[upscale:ort]`，那是 `run_tiled` 的共用标签，实际是 NPU 分块。尚未做与 CPU 结果的目视对比。

排除的方向：让 LayerNormalization 直接沿第 0 维归一化（把特征图重排成 `[C, N]`，不需要转置）。XE90 的编译器没有这个形状的现成内核，会尝试生成内核，而生成内核在本环境初始化失败（与 fp16 Pad 相同的 `TbeInitialize failed`），不可用。

改写后的逐内核分解（4330 ms）：LayerNorm 三种内核合计约 1030 ms，普通转置 592 ms，矩阵乘 387 ms，
卷积前后的布局转换 567 ms，剩余的按单行循环的转置 110 次共 464 ms（每个块前向仍需要的一次 4 维转置），
逐元素运算约 800 ms。接下来最大的是 LayerNorm 及其前后的转置。

## 2026-12-29（下午）：LayerNorm 与 FFN 转置的进一步尝试（均未采用）

重新取逐内核计时（4411 ms）：LayerNorm 三种内核合计约 1035 ms（`layernorm_w_perf` 35 次共 519 ms、
`layernorm_last_dim_nd` 29 次共 338 ms、`LayerNormV4` 46 次共 178 ms），普通转置 588 ms，卷积前后的
布局转换 578 ms，按单行循环的转置 465 ms，矩阵乘 406 ms，逐元素运算约 800 ms。

**慢的 LayerNorm 是哪一处。** `layernorm_last_dim_nd` 里有 11 次各 27–33 ms，是解码器第 1 级 6 个块里
注意力内部的归一化（96 通道、384×384，约 1400 万元素）。把 `decoder_level1.0` 连同整图里的真实输入一起
取出来单独运行（`extract_range.py`），整块 181 ms，与它在整图里的耗时一致，可以用它做对照。一个块里有三个
LayerNorm：块开头的 norm1 和注意力之后的 norm2（各 48 通道）各约 6 ms，编译器为它们选用 `LayerNormV4`；
只有注意力内部那个 96 通道的被编成 `last_dim_nd`，要 33 ms，而它在 12-28 的微基准里只要约 15 ms。

针对这一处试过的等价写法（主机上与改写前逐位相同，均在取出的块上实测）：

| 改写 | 结果 |
|---|---|
| 交换该 LayerNorm 输入加法的两个操作数 | LayerNorm 仍约 30 ms |
| 在加法与转置之间、或转置与卷积之间插入“与 fp16 最小值取较大者”（对数据无影响） | 仍约 30–33 ms |
| 这一处的缩放、平移从 LayerNormalization 里拆出来，放到转置之后 | 需要编译器生成新内核，本环境不可用 |
| 卷积改成在通道在后的布局上做矩阵乘 | 192×96 的微模型上 14.5 ms，原写法 7.1 ms |
| 把 norm1、norm2 改成三维或二维重排的写法 | 它们从约 6 ms 变成约 29 ms，更慢 |

**FFN 两端的转置。** 每个 FFN 前后各有一次 4 维转置（第 1 级的块里 12.4 + 11.6 ms），全模型合计约 0.46 s。
按第 ⑤ 步的思路，把 token 矩阵换成转置形式、矩阵乘改成常量在左（`[80,8] @ [N,8,8]`），可以不转置；
但微模型里这种写法在 XE90 上比常量在右慢 13 倍（1078 ms 对 83 ms），不能用。

结论：这两处暂时没有不改变数值的改写可用。新增的工具：`extract_range.py`（按节点范围取出一
段，并用整图的真实输入值作为输入）、`scripts/npu/device/prof_one.ps1`（单个模型的逐内核计时，
只取本次运行写出的文件）。

## 2026-12-29 晚：encoder_level3 的 36 个 LayerNorm 改成 token 优先的 3D 视图，4.33 s → 3.87 s

上一版模型（77,905,559 B，sha256 `2EFE9228…`，4.33 s/块）的逐内核计时里 LayerNorm 三种内核约 1030 ms，其中 `executor_layernorm_w_perf` 35 次各 14.7 ms（515 ms）。XE90 微基准（`om_run_perf`，fp16 模型、FP32 输入）显示同一份 LayerNorm 在不同形状下编译出的内核差别很大：

| 形状 / 写法 | 选到的内核 | 耗时 |
|---|---|---:|
| `[1,9216,192]`（3D，token 优先，图输入） | `LayerNormV4` | 1.8–2.0 ms |
| `[1,96,96,192]`（4D NHWC，图输入） | `executor_layernorm_w_perf` | 15.7 ms |
| `[1,384,384,96]`、`[1,384,384,48]`、`[1,192,192,192]`、`[1,192,192,96]` | `LayerNormV4` | 3.7–11.2 ms |
| `Conv → Reshape → Transpose[0,2,1]` 后 LN `(1,9216,192)` | `LayerNormV4` | 4.1–4.3 ms |
| `Conv → Transpose[0,2,3,1]` 后 LN `(1,96,96,192)` | `layernorm_w_perf` | 19.4 ms |

模型里 `encoder_level3` 的 36 个 LayerNorm 在图里是 NHWC 形式：`Transpose[0,2,3,1] → LayerNormalization → Transpose[0,3,1,2]`，形状 `(1,96,96,192)` → 编译成 `layernorm_w_perf`。
**改写**：新脚本 `scripts/npu/shake_xe90/6_ln3d_tokens.py`（默认 `e3` 模式）把这 36 个 LN 换成 token 优先的 3D 视图：

```
Reshape[1,192,96,96 → 1,192,9216] → Transpose[0,2,1] → LN (1,9216,192) → Transpose[0,2,1] → Reshape → [1,192,96,96]
```

用法（接在 `5_ffn_block_transpose.py` 输出的 `shake_np_ffn.onnx` 上）：

```bash
$PY $S/6_ln3d_tokens.py shake_np_ffn.onnx shake_np_ffn_ln3d.onnx e3
bash $E/4_omg_compile.sh $D/shake_np_ffn_ln3d.onnx shake_np_ffn_ln3d om
```

- `all` 模式会把全部 110 个 LN 都改成 token 视图，实测 4511–4517 ms（更慢），不可用；`e3` 模式正好是 36 个。
- 主机 ORT：改写图与原图输出逐位相同（maxdiff 0）；节点数 2383 → 2455（每个 LN 前后各加一个 Reshape）。
- 设备结果（XE90，PerfMode 4，`fix/input.bin`，交错 A/B 3 轮）：改前 4334.9 / 4335.9 / 4338.8 ms，改后 **3869.9 / 3871.6 / 3876.5 ms**；4 个自然图像块改前 4339.5–4342.9 ms，改后 3886.5–3898.1 ms。约快 460 ms（10.6%）。
- 逐内核：`layernorm_w_perf` 35 次 515 ms 消失；全部 110 个 LN 现在由 64 次 `layernorm_last_dim_nd`（约 402 ms）与 46 次 `LayerNormV4`（约 178 ms）完成；其它类别不变（布局 1880 ms、注意力 387 ms、卷积 225 ms）。
- 精度（4 个自然图像块对 golden）：改前 cos 0.999999844 / 0.999999763 / 0.999999451 / 0.999999719，平均绝对偏差 1.31 / 1.97 / 1.78 / 2.32e-4；改后 cos 0.999999847 / 0.999999747 / 0.999999446 / 0.999999720，平均绝对偏差 1.30 / 2.00 / 1.78 / 2.31e-4。与 golden 的精度相同，满足既有验收（cos ≥ 0.999999、meanabs ≤ 0.000232）。设备输出与旧模型有很小的舍入差（自然块平均 5.4–7.0e-5，最大 0.0039）。
- 模型文件 `shake_reduction_npu.om` 77,951,021 B，sha256 `fd0f24c4…b91434`（旧 77,905,559 B，sha `2EFE9228…`）。用脚本重新生成的图（`e3`）编译得到 77,920,363 B，设备 3869–3872 ms，同一结果。
- 注：OMG 编译不是逐位可复现（同一个 onnx 两次编译 sha 不同），但两次都是 3.87 s。

## 2026-12-29 晚（第 10 轮）：新模型的逐内核构成与 3D 转置改写（负结果）

新模型（`shake_np_ffn.om`，3.87 s / 3873 ms，2304 个内核）的逐内核构成（`hiai_prof_summary.py`）：

| 类别 | 时间 | 占比 | 主要内核（次数 × 均值 = 合计） |
|---|---:|---:|---|
| 布局 | 1880 ms | 48.5% | `permute_multiple_row_loop_twobyte` 302×1.96=593 ms；`permute_single_row_loop_twobyte` 110×4.25=467 ms；`five2four` 219×1.36=297 ms；`four2five` 274×0.96=263 ms；`strided_slice_2byte` 193×0.71=137 ms |
| 逐元素 | 1381 ms | 35.7% | `layernorm_last_dim_nd` 64×6.28=402 ms；`LayerNormV4` 46×3.86=178 ms；`gelu_half_nd` 54×2.38=128 ms；`mul_scalar` 54×1.75=94 ms；`Mul`（FFN 块内）30×3.01=90 ms；`mul_eltwise` 141×0.61=86 ms；`reshape_nd` 110×1.09=120 ms |
| 注意力 | 387 ms | 10.0% | `BatchMatMulV2` 276×1.40 |
| 卷积 | 225 ms | 5.8% | 含 depthwise 82×3.15=258 ms 等 |

**试过的改写（未采用）**：把 `Reshape[A,B,C,D] → Transpose[0,1,3,2] → Reshape` 折叠成 `Reshape[A·B,C,D] → Transpose[0,2,1] → Reshape`（把不参与转置的前导两维并起来；转置后的平坦顺序不变，主机 ORT 输出逐位相同）。

- 微基准（XE90，`[384,12,8,96]` 的 4D 转置）：4D 形式 3.85–3.94 ms，3D 折叠 3.31–3.38 ms（快约 14%）。
- 整图上做（192 组，改写脚本未入库，已随临时目录在 2026-12-29 清理；改写规则即本条开头所述）：编译 77,950,581 B、0 个不支持算子；XE90 交错 3 轮：基线 3855.5 / 3867.0 / 3867.1 ms，改写后 3860.2 / 3860.9 / 3865.7 ms——**在噪声范围内，没有收益**，不采用。说明这 14% 只是转置算子单独运行时的差别，整图里编译器给两种写法同样的开销。
- 其余大项（110 次按单行循环的转置是注意力/FFN 块里的 8×8 块转置；`permute_multiple_row` 多为 LayerNorm 前后的布局转换——上一节 `permute_micro.py` 的六种形状表已证明只有 192×96 改用 3D 有收益）目前没有找到新的等价写法。
