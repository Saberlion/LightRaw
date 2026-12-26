#!/bin/bash
# SAM ViT-b encoder for XE90 with chunked window attention: ORT check against
# the float model, golden data, whole-graph compile.
# usage: build_chunk.sh <chunks> [om|omc]
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/sam_xe90
D=/home/w/cann92/work/samxe
C=$1
TARGET=${2:-om}
cd $D || exit 1
[ -f sam_float.onnx ] || bash "$S/build.sh" om > /dev/null 2>&1
$PY $S/4_four_d.py sam_float.onnx sam_4d.onnx 2>&1 | grep -v -i warn | tail -n 3 || exit 1
$PY $S/3_chunk_attention.py sam_4d.onnx sam_chunk$C.onnx $C 2>&1 | grep -v -i warn | tail -n 4 || exit 1
$PY - <<EOF 2>&1 | grep -v -i warn | tail -n 4
import numpy as np, onnxruntime as ort
ort.set_default_logger_severity(3)
a = ort.InferenceSession('sam_float.onnx', providers=['CPUExecutionProvider'])
b = ort.InferenceSession('sam_chunk$C.onnx', providers=['CPUExecutionProvider'])
x = np.fromfile('fix/input.bin', np.uint8).reshape(1, 3, 1024, 1024)
ra = a.run(None, {a.get_inputs()[0].name: x})[0].astype(np.float64).ravel()
rb = b.run(None, {b.get_inputs()[0].name: x})[0].astype(np.float64).ravel()
print('chunked vs float model: cos %.8f maxdiff %.6f' % (float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb))), float(np.abs(ra - rb).max())))
EOF
bash /mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh $D/sam_chunk$C.onnx sam_chunk$C $TARGET 2>&1 | grep -E 'omg rc|not supported in|unique' | sort -u
ls -la sam_chunk$C.$TARGET 2>/dev/null | awk '{print $5, $9}'
