# DepthAnything3 mono-large q8（518²）→ Kirin X90 / XE90 NPU

模型 `depth_anything_3_mono_large_q8.onnx`（373 MB，weight-only int8）原本由 2026-12-25 的临时脚本处理成 `da3_gelu.onnx` 再编译，那批脚本后来丢失。本目录是 2026-12-29 按 `docs/npu/DEPTH_ANYTHING3_CANN92.md` §2 的记录重建的预处理链，并在其中加入 fc2 的拆 K 改写。

## 流程

```bash
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/da3
W=/home/w/cann92/work/da3
bash $S/build_da3.sh /mnt/c/workspace/LightRaw/npu-models/onnx/depth_anything_3_mono_large_q8.onnx $W 4 om
```

| 步骤 | 脚本 | 作用 |
|---|---|---|
| 1 | `1_dqfold_sim.py` | 96 个 `DequantizeLinear`（int8 权重、per-channel scale）离线折成 fp32 初始值；`onnxsim` 固定 `image: [1,3,518,518]`（1781 → 1685 → 1451 节点） |
| 2 | `2_static_shape.py` | 把所有节点输出临时加为 graph output，用 ORT（518² 零输入）取实际形状，写回 1449 条 `value_info`；去掉 `14*h14` 之类未知维度 |
| 3 | `3_rewrite.py` | ① 5D 注意力头拆分 → 4D：`Reshape [N,3,H,D] → Transpose[1,0,2,3] → Gather(axis 0)×3 → Reshape [1,N,H,D] → Transpose[0,2,1,3]`；② Erf-GELU → tanh-GELU `0.5x(1+tanh(√(2/π)(x+0.044715x³)))`（Erf 在 npucl 不可编）；③（新增）FFN `fc2` 的 `Gemm [1370,4096]×[4096,1024]+bias` 沿 K 拆成 `splitk` 份（默认 4×1024）、各自 MatMul/Gemm 后相加 |
| 4 | `../esam3_decoder/4_omg_compile.sh … om` | 编译成 `.om`（FP32 权重，1.34 GB；X90 与 XE90 共用） |

辅助：`check_ort.py`（重建图与原始 q8 ONNX 在 ORT 上的输出对比）、`make_input_ref.py`（把一张自然图裁成 518²、[-1,1] 输入，并生成 ORT 参考输出）、`fc2_micro.py`（fc2 形状的微基准）。

## 2026-12-29 晚：fc2 拆 K，X90 1.40 s → 1.15 s

X90 上 DA3 `.om` 的逐内核计时（1398.6 ms）：注意力 73.5%。24 个 ViT 块里每块有一个 FFN 第二投影 `[1370,4096]×[4096,1024]` 走 `executor_batchmatmul_cube`，每次 16.14 ms（共 387.5 ms），而同样算量的 `fc1`（`[1370,1024]×[1024,4096]`）只要 4.76 ms——`fc2` 实际只跑到约 0.71 TFLOPS（`fc1` 约 2.4 TFLOPS）。微基准（`fc2_micro.py`，同形状）：直接算 18.8–19.4 ms；沿 K 拆 2 份 9.3–9.8 ms；拆 4 份 8.0–9.2 ms；拆 N 或补 M 都无效；转置写法 119–120 ms（慢）。

| 模型 | X90（3 次，自然输入 518²） | XE90（3 次） | depth 对 fp32 参考（meanabs / cos） |
|---|---|---|---|
| 原 `depth_anything_3_mono_large_q8.om`（1,337,458,263 B） | 1404.6 / 1404.6 / 1405.6 ms | 892.0 / 896.8 / 894.9 ms | X90 0.00124 / 0.999999417；XE90 0.00278 / 0.999998694 |
| **新模型（fc2 split-K=4，1,337,614,055 B，sha256 `6bdc67cb…`）** | **1148.9 / 1147.9 / 1153.0 ms** | **887.0 / 888.1 / 888.6 ms** | X90 0.00106 / 0.999999505；XE90 0.00137 / 0.999999419 |

- X90：约快 255 ms（18%）；XE90：约快 7 ms（0.8%），精度在两台设备上都不劣于旧模型。
- 编译 `omg rc=0`、`not supported in npucl store` 0；设备日志 `partition type NPU:1, CPU:1`（与旧模型相同）。
- 输出与旧模型有小幅舍入差（X90 depth maxdiff 0.00195、meanabs 0.00037）；sky 只有稀疏非零值，两者一致。
- 旧模型备份：仓库外 `tmp-npu/depth_anything_3_mono_large_q8.om.bak-20261229`。
- 原始 q8 ONNX 在 `npu-models/onnx/depth_anything_3_mono_large_q8.onnx`（脚本从这里重建，不再依赖丢失的中间图）。
