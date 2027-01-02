#!/bin/bash
# Build the minimal MatMul with a runtime weight input for Mate 80.
PY=/home/w/cann92/venv310/bin/python
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh
D=${1:-/home/w/cann92/work/weight_input}
"$PY" /mnt/c/workspace/LightRaw/scripts/npu/device/make_weight_input_micro.py "$D" || exit 1
bash "$E" "$D/weight_input.onnx" weight_input om > "$D/compile.log" 2>&1 || { tail -20 "$D/weight_input.log"; exit 1; }
stat -c 'weight_input.om %s bytes' "$D/weight_input.om"
