# Run the validated single-graph XE90 Shake Reduction NPU model (no HAP).
# usage: run_shake.ps1 [-Target <serial>] [-Runs 1]
param([string]$Target = '7QB0126509000017', [int]$Runs = 1)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
& "$repo\scripts\npu\device\run_standalone.ps1" `
    -Model "$repo\src-tauri\libs\ohos\models\shake_reduction_npu.om" `
    -Target $Target -Runs $Runs
exit $LASTEXITCODE
