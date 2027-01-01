# Deploy + run the OSOR decoder end-to-end on the phone via executable (no HAP).
# Hybrid: seg0-2 NPU (.om, HIAI) + seg3 CPU ORT (.onnx) — seg3 768x768 feature maps
# exceed NPU memory, so it runs on CPU ORT. Plan-driven via om_run_birefnet_hybrid.
# Prereqs (WSL work/osor): decoder rank-4 InstanceNorm + attention split-K rewrite,
# osor_graph_split.py at Resize boundaries 375/560/746 -> dec_segs/osor_dec_seg{0..3}.
# usage: run_osor_decoder.ps1 [-Target <id>] [-Iters 1]
param([string]$Target = '62U0125625000003', [int]$Iters = 1)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/osor_dec'
$w = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\osor\dec_segs'
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\om_run_birefnet_hybrid" "$Dev/om_run_birefnet_hybrid" 2>&1 | Out-Null
hdc -t $Target file send "$repo\src-tauri\libs\ohos\arm64-v8a\libonnxruntime.so" "$Dev/libonnxruntime.so" 2>&1 | Out-Null
for ($k = 0; $k -le 2; $k++) { hdc -t $Target file send "$w\osor_dec_seg$k.om" "$Dev/osor_dec_seg$k.om" 2>&1 | Out-Null }
hdc -t $Target file send "$w\osor_dec_seg3.onnx" "$Dev/osor_dec_seg3.onnx" 2>&1 | Out-Null
$plan = "osor_dec_seg0.om in s0`nosor_dec_seg1.om s0 s1`nosor_dec_seg2.om s1 s2`nosor_dec_seg3.onnx s2 final"
[IO.File]::WriteAllText("$repo\tmp-npu\dec_plan.txt", $plan.Replace("`r`n", "`n"))
hdc -t $Target file send "$repo\tmp-npu\dec_plan.txt" "$Dev/dec_plan.txt" 2>&1 | Out-Null
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; dd if=/dev/zero of=dec_in.bin bs=147456 count=1 2>/dev/null; chmod 755 om_run_birefnet_hybrid; ./om_run_birefnet_hybrid dec_plan.txt dec_in.bin dec_out.bin $Iters 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'LOADED|RUN|step|failed|missing' }
