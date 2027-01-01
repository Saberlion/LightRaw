# Deploy + run the OSOR-SDXL UNet on the phone via CPU ORT (no HAP). The NPU route
# crashes the Mate 80 runtime (LLMLoraAFusionPass bug, arch 3113); CPU ORT is the
# functional fallback. The q8 model (~2.45 GiB) OOMs with the default ORT arena, so
# ort_bench_mem disables the CPU arena + mem pattern and runs sequential execution
# (ORT_ENABLE_BASIC) to keep peak RSS within phone RAM. ~85s per inference.
# Prereqs (WSL work/osor): osor_sdxl_unet_q8.onnx + .data (the q8 source).
# usage: run_osor_unet.ps1 [-Target <id>] [-Iters 1]
param([string]$Target = '62U0125625000003', [int]$Iters = 1)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/osor_dec'
$w = '\\wsl.localhost\Ubuntu-24.04\home\w\cann92\work\osor'
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\ort_bench_mem" "$Dev/ort_bench_mem" 2>&1 | Out-Null
hdc -t $Target file send "$repo\src-tauri\libs\ohos\arm64-v8a\libonnxruntime.so" "$Dev/libonnxruntime.so" 2>&1 | Out-Null
hdc -t $Target file send "$w\osor_sdxl_unet_q8.onnx" "$Dev/osor_sdxl_unet_q8.onnx" 2>&1 | Out-Null
hdc -t $Target file send "$w\osor_sdxl_unet_q8.onnx.data" "$Dev/osor_sdxl_unet_q8.onnx.data" 2>&1 | Out-Null
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; dd if=/dev/zero of=unet_in.bin bs=331776 count=1 2>/dev/null; chmod 755 ort_bench_mem; ./ort_bench_mem osor_sdxl_unet_q8.onnx unet_out 4 $Iters 1 unet_in.bin f32 1,9,96,96 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'CPU ORT|Run|error|fail|CreateSession' }