# Deploy + run the ESAM3 staged decoder end-to-end on the phone via executable (no HAP).
# 6 NPU stages (HIAI) + geometry & 5 glue (CPU ORT), name-based tensor dataflow.
# stage5 must be the rank-4 InstanceNorm-rewritten build (work/esam3dec/stages/stage5_inrw.om);
# the stock stage5.om fails on Mate 80 (InstanceNorm kernel). Regenerate it via
# scripts/npu/object_removal/rewrite_instancenorm.py on the 9_split_stages.py stage5.onnx.
# stage0 must be the V-pad-reverted build (work/esam3dec/stages/stage0_nopadv.om): the
# stock stage0 carries the XE90-only V-pad-128 attn@V which is ~2.6x slower on Mate 80
# (~X90, plain N=32 is faster). Regenerate via scripts/npu/esam3_decoder/revert_padv.py on stages/stage0.onnx.
# usage: run_esam3_staged.ps1 [-Target <id>] [-Iters 1]
param([string]$Target = '62U0125625000003', [int]$Iters = 1)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/esam3staged'
$models = "$repo\src-tauri\libs\ohos\models"
$stage0 = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\esam3dec\stages\stage0_nopadv.om'
$stage5 = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\esam3dec\stages\stage5_inrw.om'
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
