# Deploy + run the segmented OSOR-SDXL UNet on Mate 80 NPU via executable (no HAP).
# Requires the rewritten segments from work/osor/unet_npu_segs (InstanceNorm pooled
# reductions + batch-1 3D MatMul squeezed to 2D). The image input is zeros by default;
# other root inputs (pe) are zero-filled with ZERO_ROOT_INPUTS=1 for the standalone test.
# usage: run_osor_unet_npu.ps1 [-Target <id>] [-Iters 1]
param([string]$Target = '62U0125625000003', [int]$Iters = 1)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/osor_unet_npu'
$w = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\osor\unet_npu_segs'
wsl -d Ubuntu-24.04 -- /home/w/cann92/venv310/bin/python /mnt/c/workspace/LightRaw/scripts/npu/object_removal/make_unet_plan.py /home/w/cann92/work/osor/unet_npu_segs /home/w/cann92/work/osor/unet_npu_segs/unet_plan.txt 2>$null | Out-Null
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\om_run_birefnet_hybrid" "$Dev/om_run_birefnet_hybrid" 2>&1 | Out-Null
hdc -t $Target file send "$repo\src-tauri\libs\ohos\arm64-v8a\libonnxruntime.so" "$Dev/libonnxruntime.so" 2>&1 | Out-Null
Get-ChildItem "$w\unet_seg*.om" | ForEach-Object { hdc -t $Target file send $_.FullName "$Dev/$($_.Name)" 2>&1 | Out-Null }
hdc -t $Target file send "$w\unet_plan.txt" "$Dev/unet_plan.txt" 2>&1 | Out-Null
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; dd if=/dev/zero of=unet_in.bin bs=331776 count=1 2>/dev/null; chmod 755 om_run_birefnet_hybrid; ZERO_ROOT_INPUTS=1 STREAM_MODELS=1 ./om_run_birefnet_hybrid unet_plan.txt unet_in.bin unet_npu_out.bin $Iters 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'LOADED|RUN|step|failed|missing|zero root|wrote' }
