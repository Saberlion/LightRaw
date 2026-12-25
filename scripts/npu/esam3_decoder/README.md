# ESAM3 decoder → Kirin X90 NPU（两段式流水线）

把 app 的 ESAM3 解码器 `efficientsam3_ev_m_decoder.onnx` 拆成「几何部分（CPU, ORT）」+「Transformer 部分（NPU, `.omc`）」，
并给 NPU 部分加上设备验证过的修复。背景与逐项依据见
[`docs/npu/ESAM3_DECODER_CANN92.md`](../../../docs/npu/ESAM3_DECODER_CANN92.md)（§2 的改写表、Round 65 的三个修复）。

## 运行（WSL Ubuntu-24.04）

```bash
PY=/home/w/cann92/venv310/bin/python          # onnx 1.17 / onnxsim 0.7.3 / onnxruntime 1.23
W=/home/w/cann92/work/esam3dec; mkdir -p $W
SRC=/mnt/c/workspace/LightRaw/src-tauri/libs/ohos/models/efficientsam3_ev_m_decoder.onnx
S=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder

$PY $S/1_simplify.py $SRC $W/dec_sim.onnx                 # onnxsim，静态形状：4664 -> 2054 节点
$PY $S/2_split_and_fix.py $W/dec_sim.onnx $W              # -> esam3_dec_geo.onnx, esam3_dec_tf.onnx
$PY $S/3_verify_equivalence.py $W                         # ORT：拆分+修复 vs 原图，4 个输出 cos 应为 1.0
bash $S/4_omg_compile.sh $W/esam3_dec_tf.onnx tf          # OMG(kirinx90, .omc) + tf.unsupported.txt
```

## 步骤说明

| 步骤 | 做什么 |
|---|---|
| `1_simplify.py` | onnxsim 固定形状简化（`sys.setrecursionlimit(200000)`），去掉 1654 个 Constant/Shape 链 |
| `2_split_and_fix.py` | **切分**：所有喂给 `/geometry_encoder/*` 的节点（287 个）归 CPU，其余 1767 个归 NPU；两段之间只有 4 个张量（`/geometry_encoder/encode_norm/LayerNormalization_output_0`、`/geometry_encoder/GreaterOrEqual_output_0`、`/Transpose_output_0`、`/Transpose_1_output_0`），NPU 段没有反向依赖。NPU 段共 8 个输入：`fpn_0`、`fpn_1`、`language_features`、`language_padding` + 上述 4 个边界张量。**修复**：① 输出 Gather 的索引 −1 → 5（4 个 Gather 共用同一个索引常量）；② 掩码 Einsum `bqc,bchw->bqhw` → 对 `[1,256,288,288]` 按行切成两半、各做一次 MatMul 再拼接（设备上列数超过约 4.1 万的 MatMul 会算错）；③ 10 个「零常量 + 张量」的 Concat → `Slice(x, 0:1) * 0`；④ `Greater(padding, 0.5)` → `Equal(padding, 1)`、对 BOOL 张量取 `[0]` 的 Gather → Identity、`Sign(x)` → `Max(Min(x * 1e30, 1), -1)` |
| `3_verify_equivalence.py` | 两组随机输入（含/不含 exemplar、有无 padding）下，原模型 vs 两段式：4 个输出的余弦相似度；并确认 NPU 段里不再有索引 −1 的 Gather |
| `4_omg_compile.sh` | OMG 编译 `.omc`，输出分区信息与未支持算子清单 `<out>.unsupported.txt`（每行 `类型 节点名`） |

## 约定与前提

- `language_padding` 必须是 0/1（文本编码器输出的掩码）；`Equal(x, 1)` 只在这时与 `x > 0.5` 等价。
- `exemplar_boxes / exemplar_labels / exemplar_mask` 只被几何部分使用；app 固定传 `zeros(8,1,4)`、`zeros(8,1)`、`ones(1,8)`。
- `Clip` 不能用来代替 `Sign`：ORT 要求 min/max 是标量，而设备的 ClipByValue 要求与输入同维数。
- 转换产物（`.onnx` / `.omc`）放在 WSL 工作目录，不入库；发布用的最终 `.om` / `.omc` 放 `src-tauri/libs/ohos/models/` 并登记到 `scripts/npu-models.manifest.json`。

## 当前状态（2026-12-26）

- 步骤 1–3 通过：两段式与原模型在 ORT 上完全等价（4 个输出 cos 均为 1.00000000）。
- 步骤 4：OMG 编译成功（`tf.omc` 约 130 MB），但有 **109 个节点不在 NPU 支持库内**
  （`ExpandDims` 23、`RealDiv` 20、`Add` 18、`Squeeze` 13、`Permute` 13、`Sub` 10、`Reshape` 5、
  `dot_prod_scoring` 下的 `ReduceSum`/`BatchMatMul`/`LogicalNot`、`CastT`、`BroadcastTo`），
  NPUCL 分区因此超过 9 个，OMG 把整图回退到 CPU——**这个 `.omc` 还不能上设备当 NPU 模型用**。
- 下一步：把这些 5D 注意力掩码路径（encoder/decoder 各层的 `Squeeze`/`ExpandDims`/`Permute`）、动态形状的
  `RealDiv`/`Add`/`Sub` 和 `dot_prod_scoring` 改写成 NPU 支持的 4D/float 形式（见
  `ESAM3_DECODER_CANN92.md` 中「全面 4D 化 / int64→int32」的各轮记录），直到未支持节点为 0 且分区为 `NPU:x CPU:≤1`；
  然后在 X90 上用 `om_run_perf` 对拍 ORT 参考并计时，再接入应用。
