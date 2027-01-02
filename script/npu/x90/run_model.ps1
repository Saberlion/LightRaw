# Run one adapted .om/.omc model on a Kirin X90 device via executable (no HAP).
# usage: run_model.ps1 -Model <path> [-Target <serial>] [-Runs 2] [-PullOut]
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [string]$Target = '3QC0124C03000184',
    [int]$Runs = 2,
    [switch]$PullOut
)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$resolved = (Resolve-Path $Model).Path
& "$repo\scripts\npu\device\run_standalone.ps1" -Model $resolved -Target $Target -Runs $Runs -PullOut:$PullOut
exit $LASTEXITCODE
