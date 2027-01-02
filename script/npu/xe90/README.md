# Kirin XE90

默认设备序列号 `7QB0126509000017`，可用 `-Target` 覆盖。XE90 只接受 `.om`，
不要向该设备部署 form-16 的 `.omc`。

```bash
# 通用单模型入口
python script/npu/xe90/run_model.py <模型.om> [--runs 2] [--pull-out]

# 已验证的 Shake Reduction 单图 NPU 模型
python script/npu/xe90/run_shake.py [--runs 1]
```

Shake 构建与改写流程见 `scripts/npu/shake_xe90/README.md`。SAM、ESAM3 等分段模型的
生成脚本分别在 `scripts/npu/sam_xe90/`、`scripts/npu/esam3_decoder/`。
