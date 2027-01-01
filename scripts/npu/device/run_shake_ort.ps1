# Deploy + run shake reduction on the phone via CPU ORT (no HAP). The NPU route crashes
# the Mate 80 NPU firmware at init (shake is XE90-specific); CPU ORT is the functional
# fallback (the app also falls back to CPU ORT). ~23s per tile.
# usage: run_shake_ort.ps1 [-Target <id>] [-Iters 1]
param([string]$Target = '62U0125625000003', [int]$Iters = 1)
$ErrorActionPreference = 'Continue'
$repo = 'C:\workspace\LightRaw'
$Dev = '/data/local/tmp/osor_dec'
hdc -t $Target shell "mkdir -p $Dev" 2>$null | Out-Null
hdc -t $Target file send "$repo\tmp-npu\devbin\ort_bench" "$Dev/ort_bench" 2>&1 | Out-Null
hdc -t $Target file send "$repo\src-tauri\libs\ohos\arm64-v8a\libonnxruntime.so" "$Dev/libonnxruntime.so" 2>&1 | Out-Null
hdc -t $Target file send "$repo\npu-models\onnx\fftformer_realblur_j_rapidraw.onnx" "$Dev/fftformer_realblur_j_rapidraw.onnx" 2>&1 | Out-Null
$lib = "export LD_LIBRARY_PATH=$Dev`:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"
hdc -t $Target shell "cd $Dev; $lib; ln -sf libonnxruntime.so libonnxruntime.so.1; dd if=/dev/zero of=shake_in.bin bs=1769472 count=1 2>/dev/null; chmod 755 ort_bench; ./ort_bench fftformer_realblur_j_rapidraw.onnx shake_out 4 $Iters 1 shake_in.bin f32 1,3,384,384 2>&1" 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'CPU ORT|Run|error|fail' }
