# NPU 可执行文件交付脚本

本目录提供按芯片型号分类的独立运行入口，均直接在设备上执行，不集成进 HAP。
实际模型改写、编译和设备运行实现仍统一放在 `scripts/npu/`，这里只提供稳定的
交付入口，避免同一算法出现两份实现。

| 芯片 | 目录 | 默认设备序列号 | 主要入口 |
|---|---|---|---|
| Mate 80 / Kirin9030 | `mate80/` | `62U0125625000003` | `run_all.ps1`、`run_heavy.ps1`、`build_heavy.ps1` |
| Kirin X90 | `x90/` | `3QC0124C03000184` | `run_model.ps1`、`run_birefnet.ps1` |
| Kirin XE90 | `xe90/` | `7QB0126509000017` | `run_model.ps1`、`run_shake.ps1` |

## 准备

1. Windows 主机安装 OHOS NDK，WSL 为 `Ubuntu-24.04`，`hdc` 在 PATH。
2. 设备通过 `hdc list targets` 可见；序列号与上表不同时，用 `-Target` 覆盖。
3. 首次或清理缓存后，在仓库根目录构建运行器：

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File script\npu\common\build_runners.ps1
   ```

   产物写入 `tmp-npu/devbin/`；这是可重建缓存，不是需要手工维护的源码。

## 通用验证工具（`common/`）

- `compare_outputs.py <actual.bin> <reference.bin> [--dtype f32|f16]`：输出 NaN/Inf、
  min/max/mean、cos、maxdiff、meanabs。
- `check_rollback.sh`：在设备上检查 `NPUCL > 9`、CPUCL 回退和不支持算子。
- `ort_mem_bench.sh`：CPU ORT 运行时采样峰值 VmHWM 与系统 MemAvailable。

各芯片的详细命令见对应目录的 README。
