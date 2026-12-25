#!/bin/bash
# Shake Reduction feasibility: simplify, fold hand-written LayerNorm into the
# ONNX operator, verify with ORT, compile for X90 and report.
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/shake
D=/home/w/cann92/work/shake
mkdir -p $D
cd $D || exit 1
[ -f shake.onnx ] || cp /mnt/c/workspace/LightRaw/npu-models/onnx/fftformer_realblur_j_rapidraw.onnx shake.onnx
$PY $S/shake_ln.py shake.onnx shake_ln.onnx 2>&1 | grep -v -i warn | tail -4
$PY - <<'EOF'
import numpy as np, onnx, onnxruntime as ort
ort.set_default_logger_severity(3)
a = ort.InferenceSession('shake.onnx', providers=['CPUExecutionProvider'])
b = ort.InferenceSession('shake_ln.onnx', providers=['CPUExecutionProvider'])
x = np.random.default_rng(0).uniform(0, 1, (1, 3, 384, 384)).astype(np.float32)
ra = a.run(None, {a.get_inputs()[0].name: x})[0].ravel()
rb = b.run(None, {b.get_inputs()[0].name: x})[0].ravel()
print('ORT cos %.8f maxdiff %.6f' % (float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb))), float(np.abs(ra - rb).max())))
EOF
bash /mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh $D/shake_ln.onnx shake_ln omc 2>&1 | grep -E 'omg rc|not supported in|partition|unique' | sort -u
head -12 shake_ln.unsupported.txt 2>/dev/null
