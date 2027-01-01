# Deploy + run the BiRefNet hybrid chain on the phone via executable (no HAP).
# 6 NPU phases (.om, HIAI) + 20 GridSample sampling kernels (.onnx, CPU ORT), plan-driven.
# Prereqs (WSL work/birefnet): build_birefnet_chain.sh + build_chain_xe90.sh (phases .om),
# rewrite_deform_gridsample.py on each kernel (kernel_*_gs.onnx), chain_plan_m80.txt
# (sed phase_N.omc->phase_N.om, kernel_X.omc->kernel_X_gs.onnx).
# usage: run_birefnet_hybrid.ps1 [-Target <id>] [-Iters 1]
param([string]$Target = '62U0125625000003', [int]$Iters = 1)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/birefnet_m80'
$w = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\birefnet'
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\om_run_birefnet_hybrid" "$Dev/om_run_birefnet_hybrid" 2>&1 | Out-Null
hdc -t $Target file send "$repo\src-tauri\libs\ohos\arm64-v8a\libonnxruntime.so" "$Dev/libonnxruntime.so" 2>&1 | Out-Null
hdc -t $Target file send "$repo\tmp-npu\birefnet\natural1024.f32" "$Dev/input.bin" 2>&1 | Out-Null
for ($i = 0; $i -le 5; $i++) { hdc -t $Target file send "$w\chain_xe90\phase_$i.om" "$Dev/phase_$i.om" 2>&1 | Out-Null }
Get-ChildItem "$w\chain\kernel_*_gs.onnx" | ForEach-Object { hdc -t $Target file send $_.FullName "$Dev/$($_.Name)" 2>&1 | Out-Null }
hdc -t $Target file send "$w\chain\chain_plan_m80.txt" "$Dev/chain_plan_m80.txt" 2>&1 | Out-Null
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; chmod 755 om_run_birefnet_hybrid; ./om_run_birefnet_hybrid chain_plan_m80.txt input.bin biref_out.bin $Iters 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'LOADED|RUN|step|failed|missing|exit' }
