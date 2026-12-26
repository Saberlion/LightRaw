# LaMa 快速擦除：NPU 适配（2026-12-26，进行中）

背景：应用里的 `lama_fp32w.om` 在 X90 和 XE90 上都被设备回退到 CPU 执行（见 `docs/npu/NPU_ROUTING_TABLE.md`）。
产生这个 `.om` 的图改写脚本在 2026-12-25 的清理中丢失，这里从应用使用的 `lama_fp16.onnx` 重新开始。

**现状：只完成了第一步。原始结构的模型在 XE90 上无法加载，需要重建频域分支的结构改写。**

## 流程

| 脚本 | 作用 | 结果 |
|---|---|---|
| `1_static.py` | 把动态输入固定为 768²、fp16 权重转 fp32、去掉 fp16 的类型转换、把 `Shape` 节点折叠成常量，再用 onnxsim 简化 | 通过：与原模型相比余弦相似度 1.0，3038 个节点 |
| `lama_inspect.py`、`cast_inspect.py`、`ffc_branch.py` | 查看模型结构（类型转换、频域分支的节点和形状） | 诊断工具 |

```bash
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/lama_npu
D=/home/w/cann92/work/lama; mkdir -p $D && cd $D
cp /mnt/c/workspace/LightRaw/npu-models/onnx/lama_fp16.onnx .
$PY $S/1_static.py lama_fp16.onnx lama_s768.onnx
bash /mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh $D/lama_s768.onnx lama_s768 om
```

## 发现

- 原始导出不是拓扑有序的，onnxsim 会拒绝；`Shape` 节点带 start/end 属性、`Reshape` 节点带 allowzero 属性，编译器的前端都不接受，所以要先处理。
- fp16 的类型转换不能简单删除：有的转换是把整数变成浮点，删掉后类型不一致。做法是把所有「转成 fp16」的节点改成「转成 fp32」，再去掉输入已经是 fp32 的转换。
- 原始结构编译成的 `.om`（368 MB）在 XE90 上**加载失败**。设备标记为不支持的节点：`MatMulV2` 42 个、`ExpandDims` 29 个、`BatchMatMulV2` 28 个、`StridedSliceV2` 14 个、`Squeeze` 14 个、`Reshape` 14 个。

## 下一步

重建频域分支的改写（手法记录在算子适配 skill 的 `references/lama-ffc-rewrite-case.md`）：

1. 去掉转置链：`Transpose → Unsqueeze → Reshape → MatMul → Reshape` 改成广播矩阵乘 `MatMul(D, Reshape(x))`。
2. 合并堆叠/拆分，配合 1×1 卷积的输入通道重排；块矩阵合并；BN 折叠进卷积。
3. 针对 XE90：步长不为 1 的切片（设备不支持）改成「形状重排 + 取下标」；批量的矩阵乘改成三维等批次的形式。
4. 每一步都用 ONNX Runtime 验证等价，再按 `scripts/npu/device/rollback_sweep.sh` 的方法在 XE90 上确认没有回退。

X90 上不必为 LaMa 做 NPU 版本：之前测得 NPU 版本（5.17 秒）与 CPU 回退（5.08 秒）耗时相同。