# Deploy + run the level-segmented Shake Reduction model on Mate 80 NPU (no HAP).
# The stock single graph crashes the NPU firmware at init; seven level segments run
# individually. STREAM_MODELS=1 restores/releases each segment to bound memory.
# Prereqs: work/shake/shake_np_ffn.onnx and work/shake/shake_segs (see build_unet_npu
# style pipeline with osor_unet_segment.py --cuts 157,309,633,1445,1843,2209).
# usage: run_shake_npu.ps1 [-Target <id>] [-Iters 1]
param([string]$Target = '62U0125625000003', [int]$Iters = 1)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/shake_npu'
$w = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\shake\shake_segs'
wsl -d Ubuntu-24.04 -- /home/w/cann92/venv310/bin/python /mnt/c/workspace/LightRaw/scripts/npu/object_removal/make_unet_plan.py /home/w/cann92/work/shake/shake_segs /home/w/cann92/work/shake/shake_segs/shake_plan.txt shake_seg 2>$null | Out-Null
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\om_run_birefnet_hybrid" "$Dev/om_run_birefnet_hybrid" 2>&1 | Out-Null
hdc -t $Target file send "$repo\src-tauri\libs\ohos\arm64-v8a\libonnxruntime.so" "$Dev/libonnxruntime.so" 2>&1 | Out-Null
Get-ChildItem "$w\shake_seg*.om" | ForEach-Object { hdc -t $Target file send $_.FullName "$Dev/$($_.Name)" 2>&1 | Out-Null }
hdc -t $Target file send "$w\shake_plan.txt" "$Dev/shake_plan.txt" 2>&1 | Out-Null
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; dd if=/dev/zero of=shake_in.bin bs=1769472 count=1 2>/dev/null; chmod 755 om_run_birefnet_hybrid; STREAM_MODELS=1 ./om_run_birefnet_hybrid shake_plan.txt shake_in.bin shake_npu_out.bin $Iters 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'LOADED|RUN|step|failed|missing|wrote' }
