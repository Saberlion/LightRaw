# Mate 80（Kirin9030 / NpuArch 3113）

默认设备序列号 `62U0125625000003`，可用 `-Target` 覆盖。所有入口均使用设备上的
可执行文件，不进入 HAP。

## 运行已适配模型

```bash
# 单文件模型 + SAM/ESAM3/BiRefNet 链
python script/npu/mate80/run_all.py

# 同时运行 OSOR decoder、shake、OSOR UNet 重型 NPU 链
python script/npu/mate80/run_all.py --include-heavy

# 只跑一个重型链
python script/npu/mate80/run_heavy.py --chain unet
python script/npu/mate80/run_heavy.py --chain shake
python script/npu/mate80/run_heavy.py --chain decoder
```

shake 默认使用原始分段基线；`--optimized-shake` 才启用 LayerNorm 优化混合链。
优化链的 seg4 保持原始模型，因为该段的改写版数值对拍失败。

## 重建重型模型

```bash
# 全部；复用 WSL work 目录里已有的中间图
python script/npu/mate80/build_heavy.py

# 单独重建
python script/npu/mate80/build_heavy.py --model unet
python script/npu/mate80/build_heavy.py --model shake
python script/npu/mate80/build_heavy.py --model seg3
```

需要 WSL `Ubuntu-24.04`、CANN 9.2.0 和 `/home/w/cann92/work/{osor,shake}` 中的源模型。
脚本对应 `scripts/npu/object_removal/build_unet_npu.sh`、`build_seg3_mate80.sh` 和
`scripts/npu/shake_xe90/build_mate80*.sh`。

## 已验证结果摘要

| 模型 | 实测 | 验证说明 |
|---|---:|---|
| SAM 29 段链 | run sum 约 4.16s；wall 约 12.09s | 固定种子输入对 CPU golden cos=0.99999426、0 NaN/Inf；默认折叠 16 个全局 chunk |
| ESAM3 6 段链 | 约 1.65–1.80s | 对 CPU ORT 整解码器 golden 掩码 cos=0.99995、0 NaN/Inf；默认 `stage0_head4d.om` + `stage5_ln_layout.om`（原生 LN，修复旧分解 fp16 溢出） |
| OSOR UNet | 42.95s | 0 NaN/Inf；对 CPU golden cos=0.991441，近似精度，未做真实图像目视验证 |
| shake 分段链（默认 seg3 gain-Mul + seg5 LN-拆共用） | 约 30s | 0 NaN/Inf；对 CPU 零输入 golden cos=0.99510、meanabs=1.5e-5；seg3 CPUCL→NPU、seg5 ~1.8s；`--shake-original` 回退纯原始（约 44s） |
| OSOR decoder（seg0–2 NPU + seg3 自动回退） | 约 18.7s | 0 NaN/Inf；seg3 回退链 seg3_1d→seg3_ap(~13s)→CPU ORT(~23s)；对原始 ORT cos=1.0；不是全 NPU |

完整模型清单、提速记录和限制见 `docs/npu/MATE80_PORTING.md`。
ESAM3 stage0 可用 `NPU_ESAM3_STAGE0=stage0_nopadv.om` 选择旧版做 A/B；重建命令见
`scripts/npu/esam3_decoder/build_mate80_stage0.sh`。
SAM 全局 chunk 可用 `NPU_SAM_CHUNKS=original` 回退发布版；一键重建见
`scripts/npu/sam_xe90/build_mate80_chunks.sh`。
ESAM3 stage5 默认原生 LN 版 `stage5_ln_layout.om`；`NPU_ESAM3_STAGE5=stage5_layout2.om`
或 `stage5_inrw.om` 仅作 A/B（旧 ReduceMean 分解有 fp16 方差溢出，数值不正确）。
一键重建见 `scripts/npu/esam3_decoder/build_mate80_stage5.sh`（`decomp` 参数复现旧版）。
shake seg5 默认 LN-拆共用权重版 `shake_seg5_lnu.om`；一键重建见
`scripts/npu/shake_xe90/build_mate80_seg5lnu.sh`。
shake seg3 默认 gain-Mul 改写版 `shake_seg3_gain.om`（CPUCL→NPU）；一键重建见
`scripts/npu/shake_xe90/build_mate80_seggain.sh`（默认 seg 3）。
LaMa 默认 Mate 80 混合版 `lama_m80.om`（原生 ConvTranspose + Pad 改写，~1046ms vs
lama_x90 ~1119ms）；一键重建见 `scripts/npu/lama_npu/build_m80_hybrid.sh`。HAP 与
X90/XE90 仍用 lama_x90.om。
