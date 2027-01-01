# Deploy + run the SAM ViT-b 29-segment chain on the phone via executable (no HAP).
# Pushes om_run_sam_chain + the 29 sam_vit_b_chain_*.om to a persistent dir, feeds a
# [1,3,1024,1024] u8 input (real file or zeros), runs the chain and reports timing.
# Per-segment restore (resident-all fails on Mate 80 memory). See ai/sam_chain.rs wiring.
# usage: run_sam_chain.ps1 [-Target <id>] [-Input <u8.bin>] [-Iters 2] [-PullOut]
param(
    [string]$Target = '62U0125625000003',
    [string]$Input = '',
    [int]$Iters = 2,
    [switch]$PullOut
)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/samchain'
$models = "$repo\src-tauri\libs\ohos\models"
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\om_run_sam_chain" "$Dev/om_run_sam_chain" 2>&1 | Out-Null
$segs = Get-ChildItem "$models\sam_vit_b_chain_*.om"
foreach ($s in $segs) { hdc -t $Target file send $s.FullName "$Dev/$($s.Name)" 2>&1 | Out-Null }
"pushed $($segs.Count) segments"
if ($Input) { hdc -t $Target file send $Input "$Dev/sam_in.bin" 2>&1 | Out-Null }
else { hdc -t $Target shell "dd if=/dev/zero of=$Dev/sam_in.bin bs=3145728 count=1 2>/dev/null" 2>$null | Out-Null }
$lib = "export LD_LIBRARY_PATH=/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64:$Dev"
hdc -t $Target shell "cd $Dev; $lib; chmod 755 om_run_sam_chain; ./om_run_sam_chain sam_out sam_in.bin $Iters $Dev 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'iter|wrote|failed|loaded' }
if ($PullOut) {
    New-Item -ItemType Directory -Force "$repo\tmp-npu\standalone_out" | Out-Null
    hdc -t $Target file recv "$Dev/sam_out.0.bin" "$repo\tmp-npu\standalone_out\sam_embed.bin" 2>&1 | Out-Null
    "pulled embedding -> tmp-npu\standalone_out\sam_embed.bin"
}
