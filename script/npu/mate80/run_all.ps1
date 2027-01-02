# Run the verified Mate 80 standalone NPU suite (no HAP).
# usage: run_all.ps1 [-Target <serial>] [-SkipChains] [-IncludeHeavy]
param(
    [string]$Target = '62U0125625000003',
    [switch]$SkipChains,
    [switch]$IncludeHeavy
)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
& "$repo\scripts\npu\device\run_all_standalone.ps1" -Target $Target -SkipChains:$SkipChains -IncludeHeavy:$IncludeHeavy
exit $LASTEXITCODE
