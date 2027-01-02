# Run the compiled BiRefNet X90 chain and compare its final output to the reference.
# usage: run_birefnet.ps1 [-Target <serial>] [-Iterations 3] [-SingleProcess]
param(
    [string]$Target = '3QC0124C03000184',
    [int]$Iterations = 3,
    [switch]$SingleProcess
)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
& "$repo\scripts\npu\birefnet\run_birefnet_chain_x90.ps1" `
    -Serial $Target `
    -Runner "$repo\tmp-npu\devbin\om_run_perf" `
    -ChainRunner "$repo\tmp-npu\devbin\om_run_birefnet_chain" `
    -InputFile "$repo\tmp-npu\birefnet\natural1024.f32" `
    -Ref "$repo\tmp-npu\birefnet\x90\out_nat_f32.0.bin" `
    -OutDir "$repo\tmp-npu\birefnet\x90\chain" `
    -Iterations $Iterations `
    -SingleProcess:$SingleProcess
exit $LASTEXITCODE
