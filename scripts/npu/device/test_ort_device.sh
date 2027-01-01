#!/bin/sh
cd /data/local/tmp/orttest || exit 1
export LD_LIBRARY_PATH=/data/local/tmp/orttest:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64
dd if=/dev/zero of=boxes.bin bs=3200 count=1 2>/dev/null
echo "=== ORT glue1 test:"
./ort_bench efficientsam3_ev_m_decoder_glue1.onnx gout 4 2 1 boxes.bin f32 200,1,4 2>&1
echo "exit=$?"
ls -la gout.*.bin 2>/dev/null
