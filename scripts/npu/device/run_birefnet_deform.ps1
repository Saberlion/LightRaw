# Deploy + run the BiRefNet chain with built-in CPU DeformableSample (no HAP).
# 6 NPU phases (.om, HIAI) + 20 sampling steps via the C deformable_sample builtin
# (deform_sample.c, port of ai/birefnet_deform.rs) instead of CPU ORT GridSample.
# Prereqs (WSL work/birefnet): chain_xe90/phase_N.om + chain/chain_plan_m80_deform.txt
# (sed kernel_X_gs.onnx -> kernel_X.deform). ~3.5s faster than the ORT GridSample chain.
# usage: run_birefnet_deform.ps1 [-Target <id>] [-Iters 1]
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
hdc -t $Target file send "$w\chain\chain_plan_m80_deform.txt" "$Dev/chain_plan_m80_deform.txt" 2>&1 | Out-Null
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; chmod 755 om_run_birefnet_hybrid; ./om_run_birefnet_hybrid chain_plan_m80_deform.txt input.bin biref_out.bin $Iters 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'LOADED|RUN|step|failed|missing|DEFORM|exit' }