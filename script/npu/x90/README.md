# Kirin X90

默认设备序列号 `3QC0124C03000184`，可用 `-Target` 覆盖。

```bash
# 运行一个已适配的 .om/.omc
python script/npu/x90/run_model.py <模型路径> [--runs 2] [--pull-out]

# 运行 BiRefNet X90 链并对拍参考输出
python script/npu/x90/run_birefnet.py [--iterations 3] [--single-process]
```

BiRefNet 入口复用 `scripts/npu/birefnet/run_birefnet_chain_x90.ps1`，需要
`tmp-npu/birefnet/natural1024.f32` 输入和 `tmp-npu/birefnet/x90/out_nat_f32.0.bin`
参考输出；缺失时请先按 `docs/npu/BIREFNET_NPU_OPTIMIZATION.md` 重建。

X90 自定义 Ascend C 核的构建/编图脚本位于
`scripts/npu/birefnet/deform_sample_op/`。shell 中的自定义核数值结果不能直接代表
HAP 内结果，交付前必须在应用进程内复核。
