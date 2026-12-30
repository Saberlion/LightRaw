# BiRefNet 前景蒙版：低分辨率可行性与现状

## 结论（2026-12-26）

**把现有的 1024×1024 导出模型改成较低分辨率（例如 512×512）的 ONNX 手术不可行。** 这个导出把 1024 输入的多尺度索引结构
写死在常量里，不是只改几个形状数字就能换分辨率的：

- 66 个 `Split` 的 `split` 列表按 1024 宽度切分特征图（可以按比例缩放，已做）；
- 92 个 `Reshape` 的目标形状写死了 65536（= 256×256 个 token）等数值；
- 可变形采样为 7 个金字塔层级各生成了一套显式索引表：`(32,32) … (1024,1024)` 的网格、`Clip` 的上下界
  （33/37/65/69/129/133/257/261）、`Mod`/`Slice` 的 32/64/128/256、`Expand` 的 14×14 … 252×252 索引集合等。

只缩放 `Split` 和 `Reshape` 后，形状推断在 `/bb/layers.0/blocks.0/Add` 就失败（序列长度 65536 与新形状不符）。
要正确换分辨率，需要所有索引表一起重新生成，相当于重写导出逻辑，出错后不会报错、只会给出错误的蒙版。
**要得到低分辨率版本，需要用原始训练代码重新导出模型**，本仓库没有这份代码。

这条路线原本是想同时绕开两个限制：X90 上 1024² 输入的 2.97 GB 特征图超过 1.37 GB 的 DMA 池（需要 6 段宿主链 + 自定义采样核），
以及 XE90 上 Gather 索引 2,097,152 的上限（1024² 时为 3,211,264）。

## 现状

| 设备 | 运行方式 | 原因 |
|---|---|---|
| X90 | CPU（另有一条未验证的新路线） | 已验证的 NPU 方案需要 6 段宿主链和 20 个自定义 Ascend C 采样核。当时的实验里，用 OMG 编译时自定义算子只能从编译机的平台目录加载，用 ATC 扩展路径编混合图没有跑通，所以没能集成进应用。**2026-12-26 更正**：华为 CANN 社区的 cann-local-lm 项目记录了另一种做法——把自定义算子做成 kirinx90 的 vendor 算子包，走 GE/ATC 路径编译，核会编进 `.omc`，设备可以直接运行，不需要在设备上安装算子库（`kirin-npu-cann-op-adapt/references/cann-local-lm/docs/zh/cann_lm_engine/kirinx90_device_runtime_notes.md` §5–§6）。这条路线在本项目里还没有验证。即使跑通，预计也只快 1.1–1.4 倍 |
| XE90 | CPU | 固件（form 10）不支持 `.omc`，旧格式的算子库又缺少可变形采样需要的算子 |

相关记录：`docs/npu/BIREFNET_CANN92.md`（Round 30、78–83）、`docs/npu/KIRIN_XE90_SUPPORT.md` 晚续 27–33、
`docs/npu/NPU_BLOCKERS_ANALYSIS.md` B1/B2。

## 本目录的脚本

| 脚本 | 用途 |
|---|---|
| `birefnet_reshape.py` | 把 `Split` 的切分列表按比例缩放后重新做形状推断（只完成了一半，见上） |
| `birefnet_splits.py` / `birefnet_pins.py` / `birefnet_shape_consts.py` | 列出写死 1024 输入的常量，用来判断换分辨率的难度 |
| `lowres_quality.py` / `birefnet_lowres.sh` | 若将来拿到低分辨率导出，用它比较与 1024 模型的蒙版差异（IoU、像素一致率） |
| `deform_sample_gather_poc.py` | 把单个 DeformableSample 块（H=32, K=49, C=64）改写为纯标准 ONNX 算子（全程 <=4 维），并生成 seeded 输入与 numpy 参考；X90/XE90 真机 cos 0.999959，见 `docs/npu/evidence/birefnet_npu_model_validation_2026-12-27.txt`。仅作可行性验证，性能不可用 |
| `deform_sample_op/` | 自定义 DeformableSample 算子包源码（Ascend C 核、OpDef、tiling、ONNX parser 插件）。核内部 fp32 双线性采样，输出 fp16 |
| `build_deform_kernels.sh` | 一键重建 X90 核链：打核包 → 以 vendor `customize` 安装到 `$SDK/opp` → ATC 编译 12 个 (H,K) 形状并生成测试向量 |
| `deform_sample_kernel_onnx.py` / `compile_kernel_atc.sh` / `build_kernel_shapes.sh` | 单形状 ONNX 生成 / 纯 `atc_orig` 编译 / 12 形状批量编译 |
| `deform_sample_kernel_vectors.py` | 核的测试向量与 numpy 参考（f16 feat/mod、f32 loc；采样 y 须在输出行 ±12/±3 行内） |
| `birefnet_deform_rewrite.py` | 原始 BiRefNet → `birefnet_ds.onnx`：20 个可变形块换成 4 维 `DeformableSample`，pixel-shuffle 折叠为 1×1 Conv，GAP/Resize/Shape/常量修复；需要 WSL 里的 onnxruntime 取静态形状 |
| `birefnet_split_chain.py` | 按 kernel 依赖深度切成 6 个 phase `.onnx` + 12 个 kernel `.onnx` + `chain.json`（26 步） |
| `build_chain.sh` / `gen_chain_runner.py` | ATC 编 kernel、OMG 编 phase；生成设备端 `run_chain.sh` |
| `build_birefnet_chain.sh` | 一键：重打核包 → 改写（含 host ORT 数值校验，可选传入一张 f32 输入图）→ 切分 → 编译 → 生成 runner；全部 26 个链节 NPU-only |
| `run_birefnet_chain_x90.ps1` / `compare_tensor_dump.py` | 把 `chain/` 推到 X90 执行 `run_chain.sh`（26 步，任一步 Run≠0 即停），拉回最终输出并与参考 f32 dump 比较 cos/maxdiff/NaN |
| `bisect_chain.py` | 把设备上拉回的 93 个边界张量逐个与 host 桩模型（`BIREFNET_DUMP_STUB=1` 导出的 `*.stub.onnx`）比对，定位整链里第一个算错的环节；X90 整链实测 94 个张量最低 cos 0.9988 |
| `../device/om_run_birefnet_chain.c` | 单进程串联 runner：按 `chain_plan.txt`（`gen_chain_runner.py` 生成）加载 18 个模型各一次并执行 26 步，中间张量借用输出缓冲区；X90 每轮 7.32–7.40 s（26 进程版 14.75 s） |
| `kernel_iso_test.sh` / `kernel_iso_run.sh` / `dump_block_io.py` / `compare_raw.py` | 逐核独立 golden 测试：桩模型为 12 个核各生成精确输入和参考输出，设备上单独运行后逐元素比对。**每次改核后必须先通过这套测试**，整链比对无法区分核错误和上游污染 |
| `split_by_prefix.py` / `ablate_ops.py` | 按节点名前缀把一段模型切成两段分别计时；把一类算子换成直通做消融计时（结果不正确，只看耗时） |
| `make_gridsample_micro.py` | 4D GridSample 微模型：验证 K 折进输出高度的可变形采样写法；X90 OMG 实测 `GridSampler2D` 不支持（NPU:0/CPU:1），只作路线排除证据 |
| `birefnet_patch_merging_rewrite.py` | 把 phase_0 的 6 组 Patch Merging（6 个 Slice + Concat）改写成等价的恒等 2×2 stride-2 卷积；`build_birefnet_chain.sh` 在切分后自动调用。ORT 全部 21 个输出逐位一致，X90 phase_0 从约 1.9 s 降到约 1.36 s |
| `space_depth_micro.py` | Patch Merging 的隔离微基准：比较切片、恒等卷积和高维视图（高维视图在 X90 回退 CPU，不能用） |
| `build_chain_xe90.sh` | 把 X90 链的 6 个 `phase_*.onnx` 编成 XE90 用的 `phase_*.om`（`.om` 加 FP32 权重，共约 385 MB），连同 `chain_plan.txt` 一起侧载到 XE90 的 `appdata/models/birefnet-chain/` |
| `lean_deform_rewrite.py` / `lean_deform_verify.py` / `inspect_deform.py` | CPU 路径的省内存改写：把 20 个可变形块（1×1 的除外）的采样与求和改成逐采样位置分组进行，输出 `birefnet_general_lite_lean.onnx`；`verify` 在主机上与原模型逐点比较；`inspect` 打印一个块的原始子图。见下一节 |
| `../device/ort_timeline.c` | 设备端单次冷运行的时间线：开启 ORT profiler、打印 `/proc/uptime` 戳与峰值 RSS；配合 `qa-2026-12-30/rerun/timeline_sample.sh` 每 0.25 s 采样，再用 `qa-2026-12-30/rerun/align_timeline.py` 把内存增长对齐到正在执行的算子 |

改这个核之前先读 `docs/npu/BIREFNET_NPU_OPTIMIZATION.md` §0B 和 §0C。三条在 X90 真机上确认过的经验：

- 向量运算每次不要超过 64 列。更宽的指令在写入按采样点分配的缓冲区时，最后一次重复会写到相邻的缓冲区。
- 预计算索引可以跨通道复用，不必在每个 Gather 前重算。当前核把它和权重、mod 一起放在 pass 1，
  并用 `Mul` + 3 次 `MulAddDst` 完成双线性乘加；最大核从约 2.5 s 降到约 2.0 s。
- 用 `hdc file recv` 取回输出后，先与设备上的 `md5sum` 比对再分析。取回的文件曾经与设备上的不一致。

模型文件：`birefnet_general_lite.onnx`（224 MB，hf-mirror `CyberTimon/RapidRAW-Models`）下载到 WSL 的
`/home/w/cann92/work/birefnet/`，不入库。

默认输入与参考（不入库）：`run_birefnet_chain_x90.ps1` 和 `kernel_iso_test.sh` 默认读取
`tmp-npu/birefnet/natural1024.f32` 与 `tmp-npu/birefnet/x90/out_nat_f32.0.bin`。这两个文件由
`make_natural_fixture.py` 生成（1024×1024 双三次缩放、ImageNet 归一化、NCHW；参考输出是原始
`birefnet_general_lite.onnx` 在主机 ONNX Runtime 上的输出）：

```
wsl -d Ubuntu-24.04 -- /home/w/cann92/venv310/bin/python scripts/npu/birefnet/make_natural_fixture.py \
  /home/w/cann92/work/birefnet/birefnet_general_lite.onnx <photo.jpg> /mnt/c/workspace/LightRaw/tmp-npu/birefnet
```

2026-12-29 清理临时目录后用 `docs/testing/reports/2026-11-25-evidence/devb/export01-gallery-IMG_1795623119_001.jpg`
重建；更早文档里的 cos / maxdiff 数字对应的是此前另一张自然照片。

## CPU 路径的省内存改写（2026-12-30）

没有 NPU 链的设备（手机、桌面）在 CPU 上直接跑原始 ONNX。torchvision 导出的可变形卷积把每个双线性采样点的结果
展开成 `[1, 1, 64, 49, 256, 256]`（784 MB），四路采样点相乘、求和时同时存活六块，最后 7×7 步长卷积在 ARM 上还要
再展开 822 MB 的矩阵。Mate 80 上单次冷运行的实测（`ort_timeline`，8 线程）：进程峰值 6.25 GB、耗时 29.2 s；
编辑器里打开一张 32MP 照片后再点"前景"蒙版，可用内存 4.5–5.6 GB，进程被系统查杀（BUG-2026-12-30-P08）。
线程数从 8 降到 4 峰值不变，只让耗时翻倍。

`lean_deform_rewrite.py` 对每个 3×3 / 7×7 的可变形块做等价改写（权重不动）：按采样位置分组，每组取四路采样、
乘双线性权重与调制系数后，立即用 1×1 卷积（纯矩阵乘，不再展开）累加到输出。分组大小由 `--budget-mb`
（默认 32 MB）决定：256×256 的块逐个位置处理，128×128 每 7 个一组，32×32 的块整组处理。

节点写入模型的顺序决定运行库的执行顺序：`Graph::ReverseDFSFrom` 对每个节点的输入按编号从大到小深入，
累加链若按自然顺序书写，会先把 49 个分卷积输出全部算出来再相加（峰值仍有 4.5 GB）。脚本因此把各组节点
倒序写入、累加节点正序追加，使每个分卷积在被读取前才计算。

结果（Mate 80，同一次输入，`ort_timeline` 冷运行）：

| 模型 | 会话加载 | 运行 | 进程峰值 RSS | 输出（随机输入）min / max / mean |
|---|---|---|---|---|
| 原始 `birefnet_general_lite.onnx` | 7.5 s | 29.2 s | 6.25 GB | -14.369755 / -7.937983 / -10.025863 |
| `birefnet_general_lite_lean.onnx` | 6.4 s | 10.4 s | 1.78 GB | -14.369755 / -7.937985 / -10.025864 |

数值对照（`lean_deform_verify.py`，主机 ONNX Runtime 1.23；设备上用 `natural1024.f32` 复核）：

| 输入 | 最大 \|Δlogit\| | 8 位蒙版差异 |
|---|---|---|
| `natural1024.f32`（主机） | 6.9e-05 | 0 个像素 |
| 随机输入（主机） | 4.1e-05 | 0 个像素 |
| `natural1024.f32`（Mate 80） | 6.1e-05 | 1 / 1,048,576 个像素相差 1 级，前景像素数相同（317,274） |

发布包内置改写后的文件（`build-ohos.ps1` 的 `$releaseModels`，哈希登记在 `scripts/npu-models.manifest.json`）；
`AiModels::birefnet_filename` 在有内置副本时优先使用它，并跳过原始 fp32 文件的下载。原始文件仍是其它平台的下载版本。
重建与验证：

```
wsl -d Ubuntu-24.04 -- bash -lc "cd /mnt/c/workspace/LightRaw && /home/w/cann92/venv310/bin/python \
  scripts/npu/birefnet/lean_deform_rewrite.py <原始 onnx> src-tauri/libs/ohos/models/birefnet_general_lite_lean.onnx \
  && /home/w/cann92/venv310/bin/python scripts/npu/birefnet/lean_deform_verify.py <原始 onnx> \
     src-tauri/libs/ohos/models/birefnet_general_lite_lean.onnx tmp-npu/birefnet/natural1024.f32"
powershell -File scripts\npu-models-manifest.ps1 -Write
```

## 应用内使用的是哪一部分

应用（`src-tauri/src/ai/birefnet_chain.rs`）只加载 `chain_plan.txt` 里的 6 个 `phase_*.omc`；
20 个 `kernel_*.omc` 步骤由 `src-tauri/src/ai/birefnet_deform.rs` 在 CPU 上计算，不加载这些模型。
原因：自定义 Ascend C 核在 HAP 进程内输出错误（shell 的 runner 因为能打开 `/dev/npu_direct`
而正常），见 `docs/npu/BIREFNET_NPU_OPTIMIZATION.md` §0D。本目录的 `kernel_*.omc` 只用于
设备端独立测试和逐核 golden；`chain_plan.txt` 仍按 26 步书写，两种执行方式共用同一份边界张量参考。

XE90 不能加载 `.omc`。链目录里没有 `phase_*.omc` 时，应用改用同名的 `phase_*.om`（由 `build_chain_xe90.sh`
生成，图与 X90 相同）。两台设备上 `.om` 与 `.omc` 的输入顺序都与 `chain_plan.txt` 一致，所以应用按位置写入输入。
XE90 上 6 个 phase 合计约 1.0–1.3 s，采样在主机上约 0.64–0.99 s；应用内前景蒙版热调用约 2.5 s（ORT 约 11.9 s），
蒙版与 ORT 的阈值一致率 99.87%、IoU 0.996。详见 `docs/npu/BIREFNET_NPU_OPTIMIZATION.md` §0F。

`build_birefnet_chain.sh` 还会在编译前对 `phase_0.onnx` 做两步精确改写（主机 ORT 校验 maxdiff 0）：
`birefnet_patch_merging_rewrite.py`（Patch Merging 改恒等卷积）和 `birefnet_window_pad_rewrite.py`
（24 个 Swin 窗口填充从 `[B,H,W,C]` 移到 NCHW 后再做；在 BHWC 上编译器会用很慢的 `pad_dcache`
内核，占 phase_0 的 51%）。不要把 Pad 改成常量或运行时零块的 Concat——编译器会把它折叠回同一个 Pad。
