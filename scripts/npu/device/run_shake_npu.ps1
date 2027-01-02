# Deploy + run Shake Reduction on Mate 80 NPU via executable (no HAP).
# Default uses the original level-segment chain (build_mate80.sh), the conservative
# numerical baseline. -Optimized enables the LN-decomposed/mixed chain (seg4 stays
# original because its optimized output failed the numeric comparison).
# STREAM_MODELS=1 restores/releases each segment to bound memory.
# usage: run_shake_npu.ps1 [-Target <id>] [-Iters 1] [-Original] [-Optimized] [-Input <f32.bin>]
param([string]$Target = '62U0125625000003', [int]$Iters = 1, [switch]$Original, [switch]$Optimized, [string]$Input = '')
if ($Optimized) { $Original = $false } else { $Original = $true }
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/shake_npu'
$w = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\shake\shake_segs'
if ($Original) { $prefix = 'shake_seg'; $planName = 'shake_plan.txt' } else { $prefix = 'shake_opt'; $planName = 'shake_mix_plan.txt' }
if ($Original) { $generatedPlan = 'shake_plan.txt' } else { $generatedPlan = 'shake_opt_plan.txt' }
wsl -d Ubuntu-24.04 -- /home/w/cann92/venv310/bin/python /mnt/c/workspace/LightRaw/scripts/npu/object_removal/make_unet_plan.py /home/w/cann92/work/shake/shake_segs "/home/w/cann92/work/shake/shake_segs/$generatedPlan" $prefix 2>$null | Out-Null
if (-not $Original) {
    # seg4 fails the numeric comparison after the LN rewrite; keep its original model.
    $lines = Get-Content "$w\shake_opt_plan.txt"
    $mixed = ($lines -replace '^shake_opt4\.om ', 'shake_seg4.om ') -join "`n"
    [IO.File]::WriteAllText("$w\shake_mix_plan.txt", $mixed + "`n", [Text.UTF8Encoding]::new($false))
}
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\om_run_birefnet_hybrid" "$Dev/om_run_birefnet_hybrid" 2>&1 | Out-Null
hdc -t $Target file send "$repo\src-tauri\libs\ohos\arm64-v8a\libonnxruntime.so" "$Dev/libonnxruntime.so" 2>&1 | Out-Null
Get-ChildItem "$w\$prefix*.om" | ForEach-Object { hdc -t $Target file send $_.FullName "$Dev/$($_.Name)" 2>&1 | Out-Null }
if (-not $Original) { hdc -t $Target file send "$w\shake_seg4.om" "$Dev/shake_seg4.om" 2>&1 | Out-Null }
hdc -t $Target file send "$w\$planName" "$Dev/$planName" 2>&1 | Out-Null
if ($Input) { hdc -t $Target file send $Input "$Dev/shake_in.bin" 2>&1 | Out-Null }
else { hdc -t $Target shell "dd if=/dev/zero of=$Dev/shake_in.bin bs=1769472 count=1 2>/dev/null" 2>$null | Out-Null }
if ($Input) { $sync = 'SYNC_INPUTS=1' } else { $sync = '' }
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; chmod 755 om_run_birefnet_hybrid; STREAM_MODELS=1 $sync ./om_run_birefnet_hybrid $planName shake_in.bin shake_npu_out.bin $Iters 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'LOADED|RUN|step|failed|missing|wrote' }
