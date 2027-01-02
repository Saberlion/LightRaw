# Build the OHOS device runners from tracked sources into tmp-npu/devbin (a rebuildable
# cache used by the existing scripts/npu runners). Run on the Windows host with the
# OHOS NDK installed. usage: build_runners.ps1 [-Only name]
param([string]$Only = '')
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$dev = "$repo\scripts\npu\device"
$out = "$repo\tmp-npu\devbin"
$ndk = "$env:USERPROFILE\ohos-devstudio\sdk\default\openharmony\native"
$clang = "$ndk\llvm\bin\clang.exe"
if (-not (Test-Path $clang)) { throw "OHOS NDK clang not found: $clang" }
New-Item -ItemType Directory -Force $out | Out-Null
$ortInc = "$repo\src-tauri\vendor\onnxruntime\include\onnxruntime\core\session"
$ortLib = "$repo\src-tauri\libs\ohos\arm64-v8a"
$nnrtLib = "$ndk\sysroot\usr\lib\aarch64-linux-ohos"

function Build-One([string]$Name, [string[]]$Sources, [string[]]$Libraries, [string[]]$Includes = @()) {
    if ($Only -and $Name -ne $Only) { return }
    $clangArgs = @('--target=aarch64-linux-ohos', "--sysroot=$ndk\sysroot", '-O2', '-Wno-unused-result', '-o', "$out\$Name")
    foreach ($inc in $Includes) { $clangArgs += "-I$inc" }
    foreach ($src in $Sources) { $clangArgs += "$dev\$src" }
    $clangArgs += "-L$ortLib"
    $clangArgs += "-L$nnrtLib"
    $clangArgs += $Libraries
    & $clang @clangArgs
    if ($LASTEXITCODE -ne 0) { throw "failed to build $Name ($LASTEXITCODE)" }
    "built $Name"
}

Build-One 'om_run_perf' @('om_run_perf.c') @('-ldl')
Build-One 'om_contract' @('om_contract.c') @('-ldl')
Build-One 'om_run_sam_chain' @('om_run_sam_chain.c') @('-ldl')
Build-One 'om_run_birefnet_chain' @('om_run_birefnet_chain.c') @('-ldl')
Build-One 'om_run_esam3_staged' @('om_run_esam3_staged.c') @('-lonnxruntime', '-ldl') @($ortInc)
Build-One 'om_run_birefnet_hybrid' @('om_run_birefnet_hybrid.c', 'deform_sample.c') @('-lonnxruntime', '-lm', '-ldl', '-lpthread') @($ortInc)
Build-One 'ort_bench' @('ort_bench.c') @('-lonnxruntime') @($ortInc)
Build-One 'ort_bench_mem' @('ort_bench_mem.c') @('-lonnxruntime') @($ortInc)
Build-One 'nnrt_offline' @('nnrt_offline.c') @('-lneural_network_core', '-lneural_network_runtime')
Build-One 'nnrt_online_add' @('nnrt_online_add.c') @('-lneural_network_core', '-lneural_network_runtime')
Build-One 'nnrt_matmul' @('nnrt_matmul.c') @('-lneural_network_core', '-lneural_network_runtime', '-lm')
if (-not $Only -or $Only -eq 'om_run_perf') { Copy-Item "$out\om_run_perf" "$out\om_run_perf_prof" -Force }
"runner cache: $out"
