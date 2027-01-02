# Run one adapted .om model on a Kirin XE90 device via executable (no HAP).
# usage: run_model.ps1 -Model <path> [-Target <serial>] [-Runs 2] [-PullOut]
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [string]$Target = '7QB0126509000017',
    [int]$Runs = 2,
    [switch]$PullOut
)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$resolved = (Resolve-Path $Model).Path
& "$repo\scripts\npu\device\run_standalone.ps1" -Model $resolved -Target $Target -Runs $Runs -PullOut:$PullOut
exit $LASTEXITCODE
