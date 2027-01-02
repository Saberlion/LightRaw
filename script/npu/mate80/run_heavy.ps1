# Run the heavy Mate 80 NPU chains individually or together (no HAP).
# usage: run_heavy.ps1 [-Chain unet|shake|decoder|all] [-Target <serial>] [-Iters 1] [-OptimizedShake]
param(
    [ValidateSet('unet', 'shake', 'decoder', 'all')][string]$Chain = 'all',
    [string]$Target = '62U0125625000003',
    [int]$Iters = 1,
    [switch]$OptimizedShake
)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$dev = "$repo\scripts\npu\device"
if ($Chain -eq 'unet' -or $Chain -eq 'all') {
    & "$dev\run_osor_unet_npu.ps1" -Target $Target -Iters $Iters
}
if ($Chain -eq 'shake' -or $Chain -eq 'all') {
    & "$dev\run_shake_npu.ps1" -Target $Target -Iters $Iters -Optimized:$OptimizedShake
}
if ($Chain -eq 'decoder' -or $Chain -eq 'all') {
    & "$dev\run_osor_decoder.ps1" -Target $Target -Iters $Iters
}
exit $LASTEXITCODE
