# Build the heavy Mate 80 NPU models in WSL. Existing intermediate graphs are reused.
# usage: build_heavy.ps1 [-Model unet|shake|seg3|all] [-SkipShakeOpt]
param(
    [ValidateSet('unet', 'shake', 'seg3', 'all')][string]$Model = 'all',
    [switch]$SkipShakeOpt
)
$ErrorActionPreference = 'Stop'
function Invoke-NpuBuild([string]$Path) {
    & wsl -d Ubuntu-24.04 -- bash $Path
    if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE): $Path" }
}
if ($Model -eq 'unet' -or $Model -eq 'all') {
    & wsl -d Ubuntu-24.04 -- env COMPILE=1 bash /mnt/c/workspace/LightRaw/scripts/npu/object_removal/build_unet_npu.sh
    if ($LASTEXITCODE -ne 0) { throw "UNet build failed ($LASTEXITCODE)" }
}
if ($Model -eq 'shake' -or $Model -eq 'all') {
    Invoke-NpuBuild '/mnt/c/workspace/LightRaw/scripts/npu/shake_xe90/build_mate80.sh'
    if (-not $SkipShakeOpt) { Invoke-NpuBuild '/mnt/c/workspace/LightRaw/scripts/npu/shake_xe90/build_mate80_opt.sh' }
}
if ($Model -eq 'seg3' -or $Model -eq 'all') {
    Invoke-NpuBuild '/mnt/c/workspace/LightRaw/scripts/npu/object_removal/build_seg3_mate80.sh'
}
