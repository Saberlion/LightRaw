# Master standalone deployment: run all verified adapted models on the phone via
# executable (no HAP). Single-file models via run_standalone.ps1; the three chains
# (SAM / ESAM3 / BiRefNet) have their own runners. Produces a timing summary.
# usage: run_all_standalone.ps1 [-Target <id>] [-SkipChains] [-IncludeHeavy]
param([string]$Target = '62U0125625000003', [switch]$SkipChains, [switch]$IncludeHeavy)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$models = "$repo\src-tauri\libs\ohos\models"
$dev = "$repo\scripts\npu\device"
$single = @(
    'nind_v2.om',
    'lama_x90.om',
    '2xBHI_small_span_rapidraw.om',
    'depth_anything_v2_vits.om',
    'depth_anything_3_mono_large_q8.om',
    'efficientsam3_ev_m_image_encoder.om',
    'efficientsam3_ev_m_text_encoder.om',
    'clip_vision_om.om',
    'clip_text_mi2.om',
    'mediapipe_selfie_multiclass.om',
    'mediapipe_face_landmarks.om'
)
$results = @()
foreach ($m in $single) {
    $out = & powershell -NoProfile -ExecutionPolicy Bypass -File "$dev\run_standalone.ps1" -Model "$models\$m" -Target $Target -Runs 2 2>&1
    $run = ($out | Where-Object { $_ -match 'run 2:' }) -replace '.*Run = 0,\s*', '' -replace '\s*ms.*', ''
    if (-not $run) { $run = 'FAIL' }
    $results += [pscustomobject]@{ Model = $m; Ms = $run }
    "{0,-46} {1}" -f $m, $run
}
# Additional verified NPU models under npu-models/ (not the release bundle): U2Net
# segmentation (POC) and the SAM ViT-b mask decoder (app uses ORT; the NPU .om runs).
$extra = @(
    "$repo\npu-models\om\poc\u2net.om",
    "$repo\npu-models\om\kirinx90\sam_vit_b_decoder.om"
)
foreach ($m in $extra) {
    $leaf = [IO.Path]::GetFileName($m)
    $out = & powershell -NoProfile -ExecutionPolicy Bypass -File "$dev\run_standalone.ps1" -Model $m -Target $Target -Runs 2 2>&1
    $run = ($out | Where-Object { $_ -match 'run 2:' }) -replace '.*Run = 0,\s*', '' -replace '\s*ms.*', ''
    if (-not $run) { $run = 'FAIL' }
    $results += [pscustomobject]@{ Model = $leaf; Ms = $run }
    "{0,-46} {1}" -f $leaf, $run
}
if (-not $SkipChains) {
    ""
    "=== chains (own runners) ==="
    & powershell -NoProfile -ExecutionPolicy Bypass -File "$dev\run_sam_chain.ps1" -Target $Target -Iters 1 2>&1 | Where-Object { $_ -match 'iter|wrote' }
    & powershell -NoProfile -ExecutionPolicy Bypass -File "$dev\run_esam3_staged.ps1" -Target $Target -Iters 1 2>&1 | Where-Object { $_ -match 'iter|wrote' }
    & powershell -NoProfile -ExecutionPolicy Bypass -File "$dev\run_birefnet_deform.ps1" -Target $Target -Iters 1 2>&1 | Where-Object { $_ -match 'RUN|wrote' }
    if ($IncludeHeavy) {
        "=== heavy NPU chains (OSOR / shake) ==="
        & powershell -NoProfile -ExecutionPolicy Bypass -File "$dev\run_osor_decoder.ps1" -Target $Target -Iters 1 2>&1 | Where-Object { $_ -match 'RUN|failed|missing' }
        & powershell -NoProfile -ExecutionPolicy Bypass -File "$dev\run_shake_npu.ps1" -Target $Target -Iters 1 2>&1 | Where-Object { $_ -match 'RUN|failed|missing' }
        & powershell -NoProfile -ExecutionPolicy Bypass -File "$dev\run_osor_unet_npu.ps1" -Target $Target -Iters 1 2>&1 | Where-Object { $_ -match 'RUN|failed|missing' }
    }
}
""
"=== summary ==="
$results | Format-Table -AutoSize | Out-String | Write-Output
