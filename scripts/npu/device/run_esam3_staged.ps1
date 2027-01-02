# Deploy + run the ESAM3 staged decoder end-to-end on the phone via executable (no HAP).
# 6 NPU stages (HIAI) + geometry & 5 glue (CPU ORT), name-based tensor dataflow.
# stage5 uses the ln_layout build: the two InstanceNorm ops become native
# LayerNormalization over balanced H,W, then head-view + consecutive-Reshape folds.
# The older ReduceMean decomposition (stage5_layout2.om) overflows fp16 on the large
# variance reduction and yields a wrong mask; do not use it. Regenerate with
# build_mate80_stage5.sh (default mode ln).
# stage0 uses the Mate 80 head4d build: XE90-only V-padding is reverted and 52
# token/head reshape-transpose-reshape chains become explicit 4D views.
# Regenerate with scripts/npu/esam3_decoder/build_mate80_stage0.sh.
# usage: run_esam3_staged.ps1 [-Target <id>] [-Iters 1]
param([string]$Target = '62U0125625000003', [int]$Iters = 1)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/esam3staged'
$models = "$repo\src-tauri\libs\ohos\models"
$stage0 = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\esam3dec\stages\stage0_head4d.om'
$stage5 = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\esam3dec\stages\stage5_ln_layout.om'
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\om_run_esam3_staged" "$Dev/om_run_esam3_staged" 2>&1 | Out-Null
hdc -t $Target file send "$repo\src-tauri\libs\ohos\arm64-v8a\libonnxruntime.so" "$Dev/libonnxruntime.so" 2>&1 | Out-Null
hdc -t $Target file send $stage0 "$Dev/efficientsam3_ev_m_decoder_stage0.om" 2>&1 | Out-Null
for ($i = 1; $i -le 4; $i++) { hdc -t $Target file send "$models\efficientsam3_ev_m_decoder_stage$i.om" "$Dev/efficientsam3_ev_m_decoder_stage$i.om" 2>&1 | Out-Null }
hdc -t $Target file send $stage5 "$Dev/efficientsam3_ev_m_decoder_stage5.om" 2>&1 | Out-Null
hdc -t $Target file send "$models\efficientsam3_ev_m_decoder_geo.onnx" "$Dev/efficientsam3_ev_m_decoder_geo.onnx" 2>&1 | Out-Null
for ($i = 1; $i -le 5; $i++) { hdc -t $Target file send "$models\efficientsam3_ev_m_decoder_glue$i.onnx" "$Dev/efficientsam3_ev_m_decoder_glue$i.onnx" 2>&1 | Out-Null }
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; chmod 755 om_run_esam3_staged; ./om_run_esam3_staged esam3_out $Iters $Dev 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'loaded|stage\d|iter|wrote|failed|Invalid|exit' }
