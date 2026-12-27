<# Run the compiled BiRefNet X90 chain on the device and compare the final
   output with a reference f32 dump (the original fp32 model's output for the
   same input).
   usage: .\run_birefnet_chain_x90.ps1 -Serial 3QC0124C03000184 [-Ref path\out.f32] #>
param(
    [Parameter(Mandatory = $true)][string]$Serial,
    [string]$WslChainDir = '/home/w/cann92/work/birefnet/chain',
    [string]$WslDist = 'Ubuntu-24.04',
    [string]$WslPython = '/home/w/cann92/venv310/bin/python',
    [string]$Runner = 'C:\workspace\LightRaw\tmp-npu\devbin\om_run_perf',
    [string]$InputFile = 'C:\workspace\LightRaw\tmp-npu\birefnet\natural1024.f32',
    [string]$Ref = 'C:\workspace\LightRaw\tmp-npu\birefnet\x90\out_nat_f32.0.bin',
    [string]$OutDir = 'C:\workspace\LightRaw\tmp-npu\birefnet\x90\chain',
    # -SingleProcess: run the whole chain in one process (18 models loaded once, tensors
    # passed in host memory) instead of one om_run_perf process per step.
    [switch]$SingleProcess,
    [int]$Iterations = 3,
    [string]$ChainRunner = 'C:\workspace\LightRaw\tmp-npu\devbin\om_run_birefnet_chain'
)
$ErrorActionPreference = 'Stop'
$stage = Join-Path $env:TEMP "birefnet_chain_stage"
New-Item -ItemType Directory -Force -Path $stage, $OutDir | Out-Null
Get-ChildItem $stage -File | Remove-Item -Force
$wslBase = "\\wsl.localhost\$WslDist".Replace('\', '\') + $WslChainDir.Replace('/', '\')
Get-ChildItem "$wslBase\*.omc", "$wslBase\run_chain.sh", "$wslBase\chain_plan.txt" | Copy-Item -Destination $stage -Force
Copy-Item $Runner $stage -Force
if ($SingleProcess) { Copy-Item $ChainRunner $stage -Force }
"staged $((Get-ChildItem $stage -File).Count) files"

hdc -t $Serial shell "rm -rf /data/local/tmp/birefnet/chain && mkdir -p /data/local/tmp/birefnet/chain" | Out-Null
foreach ($f in Get-ChildItem $stage -File) { hdc -t $Serial file send $f.FullName "/data/local/tmp/birefnet/chain/$($f.Name)" | Out-Null }
# hdc file send keeps the source file name, so rename on the device afterwards.
hdc -t $Serial file send $InputFile /data/local/tmp/birefnet/chain/ | Out-Null
$leaf = Split-Path $InputFile -Leaf
hdc -t $Serial shell "mv /data/local/tmp/birefnet/chain/$leaf /data/local/tmp/birefnet/chain/input.bin" | Out-Null

$sw = [Diagnostics.Stopwatch]::StartNew()
$ErrorActionPreference = 'Continue'   # wsl/hdc write noise to stderr; do not treat that as an error
if ($SingleProcess) {
    hdc -t $Serial shell "cd /data/local/tmp/birefnet/chain && chmod +x om_run_birefnet_chain && ./om_run_birefnet_chain chain_plan.txt input.bin out_final.bin $Iterations 2>&1 | grep -E 'RUN|LOADED|failed'" 2>$null |
        Where-Object { $_ -notmatch '^\s*$' } | ForEach-Object { "$_" }
} else {
    hdc -t $Serial shell "cd /data/local/tmp/birefnet/chain && chmod +x om_run_perf 2>/dev/null; sh run_chain.sh" 2>$null |
        Where-Object { $_ -notmatch '^\s*$|SetPerfMode' } | ForEach-Object { "$_" }
}
"host wall: $([int]$sw.Elapsed.TotalMilliseconds) ms"

$final = Join-Path $OutDir 'out_final.bin'
Remove-Item $final -Force -ErrorAction SilentlyContinue   # never compare a stale pull
hdc -t $Serial file recv /data/local/tmp/birefnet/chain/out_final.bin $final 2>&1 | Out-Null
if ((Test-Path $final) -and (Test-Path $Ref)) {
    $wslGot = '/mnt/' + $final.Substring(0, 1).ToLower() + $final.Substring(2).Replace('\', '/')
    $wslRef = '/mnt/' + $Ref.Substring(0, 1).ToLower() + $Ref.Substring(2).Replace('\', '/')
    wsl -d $WslDist -- $WslPython /mnt/c/workspace/LightRaw/scripts/npu/birefnet/compare_tensor_dump.py $wslGot $wslRef 2>$null |
        Where-Object { $_ -notmatch 'localhost|NAT|^w s l|^\s*$' } | ForEach-Object { "compare: $_" }
} else {
    "no final output pulled (device run failed?)"
}
