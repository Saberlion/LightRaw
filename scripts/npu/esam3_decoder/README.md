# ESAM3 decoder → Kirin X90 / XE90 NPU（两段式流水线；XE90 另有分段版）

把 app 的 ESAM3 解码器 `efficientsam3_ev_m_decoder.onnx` 拆成「几何部分（CPU, ORT）」+「Transformer 部分（NPU）」，
并把 NPU 部分改写成芯片支持的形式。背景见
[`docs/npu/ESAM3_DECODER_CANN92.md`](../../../docs/npu/ESAM3_DECODER_CANN92.md)（Round 67–68）。

## 结果（2026-12-26，同一组随机输入，对比 ORT 参考）

| 设备 | 几何部分（CPU） | Transformer（NPU） | 合计 | 纯 CPU | 加速 | 数值（4 个输出的余弦相似度） |
|---|---|---|---|---|---|---|
| X90（B312，`.omc`） | 26.8 ms | 1795–1812 ms | ≈1.83 s | 2441.8 ms | ≈1.33× | 0.999988 / 0.999997 / 0.999958 / 1.000000，无 NaN/Inf |
| XE90（MOR-W52，`.om`） | — | 3486–3499 ms | ≈3.5 s | 4225 ms（此前实测） | ≈1.2× | 0.999988 / 0.999997 / 0.999957 / 1.000000，无 NaN/Inf |

CPU 基线用 `ort_bench`（ONNX Runtime，4 线程）在设备上测；NPU 用 `om_run_perf`（PerfMode 4）。

## 运行（WSL Ubuntu-24.04）

```bash
PY=/home/w/cann92/venv310/bin/python          # onnx 1.17 / onnxsim 0.7.3 / onnxruntime 1.23
W=/home/w/cann92/work/esam3dec; mkdir -p $W
SRC=/mnt/c/workspace/LightRaw/src-tauri/libs/ohos/models/efficientsam3_ev_m_decoder.onnx
S=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder

$PY $S/1_simplify.py       $SRC $W/dec_sim.onnx        # onnxsim，静态形状：4664 -> 2054 节点
$PY $S/2_split_and_fix.py  $W/dec_sim.onnx $W          # 切分 + 四组修复 -> esam3_dec_geo.onnx / esam3_dec_tf.onnx
$PY $S/3_verify_equivalence.py $W                     # ORT 等价性：4 个输出 cos 应为 1.0
bash $S/4_omg_compile.sh   $W/esam3_dec_tf.onnx tf     # 首次编译，得到 tf.unsupported.txt
$PY $S/5_npu_rewrites.py   $W/esam3_dec_tf.onnx $W/tf.unsupported.txt $W/esam3_dec_tf_npu.onnx
$PY $S/5b_tile_to_concat.py $W/esam3_dec_tf_npu.onnx $W/esam3_dec_tf_npu_t.onnx   # X90：大张量的单轴 Tile 改成拼接（见下文）
# 5c_fold_bias_tile.py（2026-12-29 晚）已于 2026-12-30 回退，不要执行：它产出的解码器在 X90 类硬件上让 NPU 天空/文本蒙版返回空结果（BUG-E2E-001，见下文）。
$PY $S/6_unshare_inits.py  $W/esam3_dec_tf_npu_t.onnx $W/esam3_dec_tf_npu_t_u.onnx   # 关键步骤，见下
$PY $S/3_verify_equivalence.py $W $W/esam3_dec_tf_npu_t_u.onnx
bash $S/4_omg_compile.sh   $W/esam3_dec_tf_npu_t_u.onnx tf_npu_t_u omc  # X90：当前发布版本（79,304,810 B，sha256 f65181ea…b66c8d）
bash $S/4_omg_compile.sh   $W/esam3_dec_tf_npu_u.onnx tf_om     om     # XE90（2026-12-29 之前的版本）
# XE90 现用版本（2026-12-29 起）：在改写步骤里再加 P,P2（见下文），然后同样拆分共用权重并编译
$PY $S/5_npu_rewrites.py   $W/esam3_dec_tf.onnx $W/tf.unsupported.txt $W/esam3_dec_tf_xe90.onnx A,B,C,D,P,P2
$PY $S/6_unshare_inits.py  $W/esam3_dec_tf_xe90.onnx $W/esam3_dec_tf_xe90_u.onnx
bash $S/4_omg_compile.sh   $W/esam3_dec_tf_xe90_u.onnx tf_om_xe90 om
bash $S/7_install_models.sh                            # 复制到 src-tauri/libs/ohos/models/
```

模型文件名不能含逗号等字符（OMG 会以 `CheckInputPathValid` 拒绝）。

X90 的 `.omc`（2026-12-29 起）在拆分共用权重之前多一步 `5b_tile_to_concat.py`：把输出不小于 100 万元素、只沿一个轴重复的 Tile 改成同一张量的多路 Concat（纯数据搬运，结果逐位相同）。解码器里有 5 个把 `[1, 200, 72, 8]` 展开成 `[1, 200, 5184, 8]` 的 Tile，X90 上每个约 100 ms，改成 72 路拼接后只要几毫秒；X90 解码器 1835 ms → 1295 ms，应用内文字蒙版 3.0 s → 2.4 s、天空蒙版 2.8 s → 2.3 s。XE90 的 `.om` 不做这一步（实测耗时不变，见 `docs/npu/ESAM3_DECODER_CANN92.md`）。

**2026-12-30：回退 `5c_fold_bias_tile.py`。** 该步编译出的解码器（80,731,499 B，sha256 `174c2055…a9d287`）在 X90 类硬件（Kirin X90 / Maleoon 916）上让默认 NPU 后端的天空蒙版与文本蒙版返回约 70 字节的空结果，而同一设备切到 CPU 后端、或换回本步之前的模型，即恢复正常：X90 上 NPU 天空蒙版 70 B，CPU 43,187 B；HAD-W72-001 上换回旧模型后 NPU 天空蒙版 216,148 B，文本蒙版随提示词正常（`logo` 89,160 B）。当时的主机等价性检查与随机输入 golden 都没有覆盖自然图像的应用路径，所以没有发现。发布清单已改回上一版本（`tf_npu_t_u.omc`，79,304,810 B，sha256 `f65181ea…b66c8d`，约 1.30 s）；重新启用这一步之前，必须先用自然照片的文本和天空蒙版做生产路径 golden。记录见 `docs/testing/reports/TEST_REPORT_2026-12-29-npu-e2e-adaptation.md`（BUG-E2E-001）与 `docs/testing/reports/TEST_REPORT_2026-12-30-qa-skill-full.md`。

**2026-12-29 晚（已回退，见上）：交叉注意力的偏置 Tile 改成常量矩阵乘，X90 解码器 1295 ms → 1188 ms。** X90 的 `.omc` 逐内核计时里有 45 次 `executor_tile_dcache` 共 72.7 ms，其中 4 次各 14.7 ms；它们是 `5_npu_rewrites.py` 为绕开“中间维广播 Add 不被 npucl 支持”而构造的 `Tile(bias)`：把 `[1,8,1,25]`（或 `[8,1,25]`）广播成 `[1,8,5184,25]`（或 `[8,201,25]`），在 6 个编码器层的 `cross_attn_image`、6 个解码器层的 `ca_text` 和 prompt 交叉注意力里共 13 处。`5c_fold_bias_tile.py` 换成“转置 → 补 15 行 0 → 与全 1 常量做 MatMul → 转置回来”：`onesT` 只有第一行是 1（形状 `[16, M]`），动态操作数在左、二维常量在右，这是 X90 上已被接受的 `outer_a_matmul` 写法；输出逐位等于原偏置，原来的 Add 保留。（直接折进 QKᵀ 矩阵乘的多一列写法在主机上等价，但设备上构建 48 列 Q 的 `Concat` 报 `executor_concat_nd` 0x56060020；常量在左的 4 维 MatMul 被判为不受支持的 BatchMatMul；去掉 Tile 直接做中间维广播 Add 也不行。）结果：X90 解码器 3 次复跑 1291.6 / 1303.9 / 1300.0 ms → **1192.6 / 1180.4 / 1191.1 ms**（约快 110 ms，8.5%），编译 `NPU:2 CPU:1`、不受支持算子 6 个与旧版相同；主机图与旧图逐位一致；设备上 4 个输出与旧模型有很小的舍入差（mask logits 最大差 0.031、cos 0.999995；pred_boxes 最大差 0.0029），经 sigmoid 映射到 0–255 后最大灰度差 0.66、没有像素差超过 1 个灰度级；两者相对 fp32 ORT 参考的误差相当（logits rms 0.0114 对 0.0116）。模型 `efficientsam3_ev_m_decoder_tf.omc` 80,731,499 B，sha256 `174c2055…a9d287`。XE90 的分段模型不做这一步（那边 Tile 只有 0.3 ms）。
XE90 专用的 P/P2：XE90 上解码器最慢的是 6 层编码器自注意力里的「注意力权重 × V」（`[1,8,5184,5184] × [1,8,5184,32]`），每次约 266 ms。把 V 的列数补到 128 后相乘再切回 32 列，同样的计算只要约 40 ms；P2 把这次复制折进生成 V 的投影权重里，不再需要运行时拼接。X90 上原写法更快，所以 `.omc` 不用这两个步骤。设备上新旧 `.om` 的四个输出逐位相同，耗时 3.50 s → 2.17 s。不要在 X90 的构建里加 P/P2。

## XE90 分段版（2026-12-29）：2.17 s → 1.33–1.41 s

XE90 的单个 `.om` 里，每个解码器层由预测框派生的「框相对位置编码」链（含 `[200, 72, 2]` 的减法）约 0.14 s，6 层合计约 0.7 s；图内任何等价改写都不更快，而且这个模型在 XE90 上没有多余的节点余量（每层多 2 个节点就整体回退 CPU）。分段版把这段计算移出 NPU 模型：

- `9_split_stages.py <tf_rw_u.onnx> <输出目录> npu` 把 Transformer 切成 6 段：stage0 = 编码器（含后面各层要用的图像 K/V 投影）+ 第 0 层（含它的框预测头），stage k = 第 k 层，stage5 另外包含像素解码器（吃 `fpn_0`/`fpn_1` 的两层卷积）和掩码头。这样跨段的只有编码器输出 `[5184, 256]`（5 MB），而不是像素解码器的两个 `[1, 256, 41472]` 掩码特征（81 MB）；`fpn` 输入则改为写进最后一段。层与层之间的 5 个「glue」ONNX 在主机的 ORT 上计算（输入是该层预测的框 `[200, 1, 4]`，约 145 个节点，全是小张量），输出下一层需要的注意力掩码的两个操作数 `[8, 201, 72, 1]`、`[8, 201, 1, 72]` 等约 1.2 MB。stage k 开头用一个广播 Add 在 NPU 上生成 `[8, 201, 5184]` 的掩码（XE90 微测 9.8 ms）。
- 编码器里把文本填充掩码沿 token 轴展开的 7 个相同的 Tile（每个约 16 ms）合并成一个与全 1 常量相乘的批量 MatMul（乘 1 结果逐位不变），输出共享。
- 不带 `npu` 参数时 glue 在主机上用一次矩阵乘算出整个掩码（主机电脑约 16 ms/层，XE90 的 CPU 约 85 ms/层，总耗时 1.73–1.87 s）；`npu` 模式更快，是现用版本。
- `build_stages.sh` 编译 6 段并把产物复制为 app 的文件名：`efficientsam3_ev_m_decoder_stage{0..5}.om` 与 `efficientsam3_ev_m_decoder_glue{1..5}.onnx`（合计 142.4 MB）。
- 设备（XE90）：NPU 6 段 1.23–1.28 s（stage0 0.91–0.95 s，stage1–4 各 14–18 ms，stage5 0.25–0.29 s）+ 主机 glue 89–124 ms = 1.33–1.41 s（单模型 2.17 s）。应用内文字蒙版 3.54 s → 2.8 s，天空蒙版 3.35 s → 2.5–2.6 s。
- 数值：与单模型 NPU 版的蒙版最多相差 1 个灰度级（文字蒙版 0.59% 的像素、天空蒙版 0.05%），两者与 CPU fp32 参考的距离相当（1.2% / 0.8% 的像素相差至多 2 级）。
- 在 XE90 上，常量在右边的 `MatMul`（`[1608, 144] × [144, 5184]`，2 维、3 维、补齐到 16 的倍数、按列拆成两半都不行）运行时返回 `0x560C0808`；常量转置后放在左边可以运行（47 ms），广播 Add 最快。微测脚本见 `docs/npu/ESAM3_DECODER_CANN92.md` 的对应小节。
- 主机 ORT 校验：`9_split_stages.py` 结束时把 6 段 + 5 个 glue 串联运行，与整图比较 4 个输出（只差浮点舍入，余弦 1.0）。

## Mate 80 stage0：显式 4D 头布局（2027-01-02）

Mate 80 在撤销 XE90 专属 V-pad-128 后，再把 52 条
`Reshape[T,H,D] → Transpose[1,0,2] → Reshape[1,H,T,D]` 折叠为
`Reshape[1,T,H,D] → Transpose[0,2,1,3]`。该改写只改变视图，节点数 647→595，
主机 ORT 的 31 个输出逐位相同、0 NaN/Inf。

```bash
bash scripts/npu/esam3_decoder/build_mate80_stage0.sh
# 输入 work/esam3dec/stages/stage0.onnx，输出同目录 stage0_head4d.om；
# 构建内自动执行 revert_padv.py、fold_head_transpose.py --verify 和 OMG 编译。
```

Mate 80 上 stage0 从约 997ms 降到 945–958ms，layout 从约 296ms 降到 185ms；
6 段链约 1.82s（原约 1.86–1.93s），最终 4 个输出与 `stage0_nopadv` 链逐位相同。
Python 运行入口默认使用该文件，可用环境变量 `NPU_ESAM3_STAGE0=stage0_nopadv.om` 回退做 A/B。

### stage5：原生 LayerNormalization（默认，数值正确且更快）

**重要更正**：旧的 `stage5_inrw`/`stage5_layout2` 用 ReduceMean 分解 InstanceNorm，
在设备上对大特征图的方差归约发生 fp16 溢出，掩码相对 CPU ORT 偏差
meanabs≈1.88（单段）/0.49（整链），**数值不正确**。此前以它为基线做的
「原生 LN 数值不合格」结论是误判。

`build_mate80_stage5.sh`（默认 mode `ln`）从 `stage5.onnx` 执行：

1. `IN_OP=layernorm rewrite_instancenorm.py`：两处 InstanceNorm 改为均衡 H,W 上的
   原生 `LayerNormalization`（内部 fp32 累加），再应用原通道仿射；
2. `fold_head_transpose.py`：折叠 1 条头布局链；
3. `fold_consecutive_reshapes.py`：绕过 5 个连续 Reshape。

每步 CPU ORT 四输出逐位/高精度一致、0 NaN/Inf。设备单段约 313–333ms（旧分解
332–385ms），整链约 1.65–1.80s。对 CPU ORT 整解码器零输入 golden：掩码
cos=0.99995、meanabs=0.034（旧分解 cos=0.9922、meanabs=0.494），显著更准。
独立 Python/PS1 入口默认 `stage5_ln_layout.om`；`NPU_ESAM3_STAGE5=stage5_layout2.om`
或 `stage5_inrw.om` 仅作 A/B 回退（数值不正确，勿作默认）。
`build_mate80_stage5.sh <dir> decomp` 可复现旧分解版供对照。

否决项：3×3 大卷积 H2/H4 halo 分行（`split_conv_h.py`）ORT 逐位一致但分支卷积只省
约 4ms、被新增 Concat 抵消；`IN_OP=affine`/`affine_scaled`（E[x²]−mean² + 仿射折叠）
单段更快（约 225–235ms）但掩码仍偏离 CPU ORT（meanabs≈0.097–1.78），不采用。

## 步骤说明

| 步骤 | 做什么 |
|---|---|
| `1_simplify.py` | onnxsim 固定形状简化，去掉 1654 个 Constant/Shape 链 |
| `2_split_and_fix.py` | **切分**：所有喂给 `/geometry_encoder/*` 的节点（287 个）归 CPU 几何部分，其余 1767 个归 NPU 部分；两段之间只有 4 个张量，NPU 部分没有反向依赖。NPU 部分共 8 个输入：`fpn_0`、`fpn_1`、`language_features`、`language_padding` + 4 个边界张量。**修复**：① 输出 Gather 的索引 −1 → 5（设备把 −1 当成 +1）；② 掩码 Einsum 改成对 `[1,256,288,288]` 按行切两半、各做一次 MatMul 再拼接（设备上列数超过约 4.1 万的 MatMul 会算错）；③ 10 个「零常量 + 张量」的 Concat → `Slice(x, 0:1) * 0`；④ `Greater(padding, 0.5)` → `Equal(padding, 1)`、对 BOOL 张量取索引 `[0]` 的 Gather → Identity、`Sign(x)` → `Max(Min(x * 1e30, 1), -1)` |
| `3_verify_equivalence.py` | 两组随机输入下，原模型 vs 两段式：4 个输出的余弦相似度 |
| `4_omg_compile.sh` | OMG 编译（`omc` 给 X90，`om` + FP32 权重给 XE90），输出分区和未支持算子清单 `<out>.unsupported.txt` |
| `5_npu_rewrites.py` | 把首次编译报告的不支持节点改写成 4 维 / 同形Broadcast 的形式（A：`Unsqueeze → Transpose(5维) → Squeeze` 合并为一个 4 维 Transpose；B：5 维逐对求和改成 Tile + 常量 one-hot MatMul；C：`dot_prod_scoring` 里的 `Cast(Not())`、`ReduceSum`、`Expand`；D：把靠广播相加/相除的操作数用 Tile 扩成相同形状）。改完必须再跑一次等价性验证 |
| `6_unshare_inits.py` | **把被多个算子共用的权重各复制一份**。不做这一步，完整模型在设备上会算出错误的数（X90 上 pred_boxes 的余弦相似度只有 0.54）；而且把中间张量暴露成输出的「裁剪图」却是对的，很容易误判成融合问题 |
| `7_install_models.sh` | 把 `esam3_dec_geo.onnx`、`tf_npu_u.omc`、`tf_om.om` 复制为 app 使用的文件名 |
| `9_split_stages.py` | XE90 分段版：按层切分 + 生成层间的 glue ONNX，并做主机 ORT 串联校验（见上） |
| `build_stages.sh` | 编译 6 段（`om` + FP32 权重）并复制为 `efficientsam3_ev_m_decoder_stage{0..5}.om` / `…_glue{1..5}.onnx` |
| `fold_head_transpose.py` / `build_mate80_stage0.sh` | Mate 80 的显式 4D 头布局改写与可复现 stage0 构建（含 ORT 逐位验证） |

编译后只剩 3 个很小的节点留在 CPU 分区（第 0 层的一个注意力 MatMul 和 `dot_prod_scoring` 的两个 MatMul），
所以分区是 `NPU:2, CPU:1`。

## 设备上的测试工具（`scripts/npu/device/`）

| 工具 | 用途 |
|---|---|
| `om_run_perf.c` | 加载 `.om`/`.omc` 并运行（PerfMode 4），按顺序读入输入文件，写出每个输出。输入顺序必须用 `om_contract` 打印的顺序 |
| `om_contract.c` | 打印模型的输入/输出名称、维度、字节数 |
| `ort_bench.c` | ONNX Runtime CPU 基线（多输入、全部输出、中位/最好/最差耗时） |
| `om_restore_time.c` / `om_restore_par.c` / `om_restore_mem.c` | 单模型的 restore 与 init 计时；多个模型在多个线程里同时 restore（检查运行时是否允许并行，以及峰值内存）；从文件恢复与从内存恢复的对比 |
| `hiai_prof_summary.py` | 解码运行时写出的逐内核性能分析文件并按内核类型汇总。先用 `OM_PROFILE_DIR=<目录> ./om_run_perf …` 运行，再从设备的 `/data/vendor/hiai/profiling/` 取回最新的 `.prof`，以 `hiai_prof_summary.py <文件> <运行毫秒数>` 汇总 |

用 OHOS NDK 交叉编译，例如：

```powershell
$ndk = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native"
& "$ndk\llvm\bin\clang.exe" --target=aarch64-linux-ohos "--sysroot=$ndk\sysroot" -O2 -std=c11 `
  "-I<src-tauri>\vendor\onnxruntime\include\onnxruntime\core\session" `
  scripts\npu\device\ort_bench.c "-L<src-tauri>\libs\ohos\arm64-v8a" -lonnxruntime -o ort_bench
```

设备上需要 `libonnxruntime.so` 及其别名 `libonnxruntime.so.1`。
`omg_probe.sh` + `probe_ref.py` 用来把中间张量暴露成输出并与 ORT 逐个对比（定位第一个算错的节点）。

## 约定与前提

- `language_padding` 必须是 0/1（文本编码器输出的掩码）；`Equal(x, 1)` 只在这时与 `x > 0.5` 等价。
- `exemplar_boxes / exemplar_labels / exemplar_mask` 只被几何部分使用；app 固定传 `zeros(8,1,4)`、`zeros(8,1)`、`ones(1,8)`。
- `Clip` 不能用来代替 `Sign`：ORT 要求 min/max 是标量，而设备的 ClipByValue 要求与输入同维数。
- ONNX 的 `Tile` 是把整个张量重复铺开，沿该轴的值变化最快（下标 `p % n`）；需要 `p // n` 的那一半用常量 one-hot MatMul。
- 转换产物（`.onnx` / `.omc` / `.om`）放在 WSL 工作目录，不入库；发布用的模型放 `src-tauri/libs/ohos/models/` 并登记在 `scripts/npu-models.manifest.json`。

## 在应用里

`AiModels::esam3_decoder()`：NPU 后端开启时，X90 用 `.omc`、XE90 用 `.om`，几何部分用 ORT 在 CPU 上先算；
模型缺失、IO 不符或初始化失败时回退到原来的 ORT 解码器；NPU 推理中途出错也会自动改用 ORT 重跑。

XE90 上如果模型目录里 11 个分段文件齐全（`esam3_decoder_staged_cann_session`），应用改用分段版（接口检查：应用提供的 4 个输入和几何部分的 4 个输出必须各是某一段的输入，最后一段给出 4 个模型输出，其余每个输入都必须由更早的段、glue 或几何部分产生）：
6 段 NPU 模型依次运行，层间的 glue 在主机 ORT 上计算，张量按 ONNX 名字在段之间传递，加载时按名字和字节数校验接口；
缺任何一个文件、接口不符或运行出错时回退到单模型（再回退到 ORT）。分段文件目前不随发布包提供，需要手动放到
`appdata/models/`。日志：`NPU mode: using the staged CANN ESAM3 decoder (6 NPU stages, 5 host glue graphs).`、
`ESAM3 decoder (staged): NPU stages … ms ([每段毫秒]), host glue … ms, total … ms`。
