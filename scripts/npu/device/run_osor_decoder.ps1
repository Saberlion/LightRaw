# Deploy + run the OSOR decoder end-to-end on the phone via executable (no HAP).
# Default: four .om segments; seg0-2 use NPU, while seg3 currently rolls back to
# CPUCL because its AvgPoolV2 partitions exceed the device limit. This is still the
# fastest verified decoder path (~19.1s), not an all-NPU claim. -CpuSeg3 uses ORT instead.
# Prereqs (WSL work/osor): dec_segs/osor_dec_seg{0..2}.om and osor_dec_seg3_1d.om.
# usage: run_osor_decoder.ps1 [-Target <id>] [-Iters 1] [-CpuSeg3]
param([string]$Target = '62U0125625000003', [int]$Iters = 1, [switch]$CpuSeg3)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/osor_dec'
$w = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\osor\dec_segs'
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\om_run_birefnet_hybrid" "$Dev/om_run_birefnet_hybrid" 2>&1 | Out-Null
hdc -t $Target file send "$repo\src-tauri\libs\ohos\arm64-v8a\libonnxruntime.so" "$Dev/libonnxruntime.so" 2>&1 | Out-Null
for ($k = 0; $k -le 2; $k++) { hdc -t $Target file send "$w\osor_dec_seg$k.om" "$Dev/osor_dec_seg$k.om" 2>&1 | Out-Null }
if ($CpuSeg3) {
    hdc -t $Target file send "$w\osor_dec_seg3.onnx" "$Dev/osor_dec_seg3.onnx" 2>&1 | Out-Null
    $seg3 = 'osor_dec_seg3.onnx'
} else {
    hdc -t $Target file send "$w\osor_dec_seg3_1d.om" "$Dev/osor_dec_seg3_1d.om" 2>&1 | Out-Null
    $seg3 = 'osor_dec_seg3_1d.om'
}
$plan = "osor_dec_seg0.om in s0`nosor_dec_seg1.om s0 s1`nosor_dec_seg2.om s1 s2`n$seg3 s2 final"
[IO.File]::WriteAllText("$repo\tmp-npu\dec_plan.txt", $plan.Replace("`r`n", "`n"))
hdc -t $Target file send "$repo\tmp-npu\dec_plan.txt" "$Dev/dec_plan.txt" 2>&1 | Out-Null
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; dd if=/dev/zero of=dec_in.bin bs=147456 count=1 2>/dev/null; chmod 755 om_run_birefnet_hybrid; ./om_run_birefnet_hybrid dec_plan.txt dec_in.bin dec_out.bin $Iters 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'LOADED|RUN|step|failed|missing' }
