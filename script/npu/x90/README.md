# Kirin X90

默认设备序列号 `3QC0124C03000184`，可用 `-Target` 覆盖。

```powershell
# 运行一个已适配的 .om/.omc
.\script\npu\x90\run_model.ps1 -Model <模型路径> [-Runs 2] [-PullOut]

# 运行 BiRefNet X90 链并对拍参考输出
.\script\npu\x90\run_birefnet.ps1 [-Iterations 3] [-SingleProcess]
```

BiRefNet 入口复用 `scripts/npu/birefnet/run_birefnet_chain_x90.ps1`，需要
`tmp-npu/birefnet/natural1024.f32` 输入和 `tmp-npu/birefnet/x90/out_nat_f32.0.bin`
参考输出；缺失时请先按 `docs/npu/BIREFNET_NPU_OPTIMIZATION.md` 重建。

X90 自定义 Ascend C 核的构建/编图脚本位于
`scripts/npu/birefnet/deform_sample_op/`。shell 中的自定义核数值结果不能直接代表
HAP 内结果，交付前必须在应用进程内复核。
