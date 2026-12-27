#!/bin/bash
# Build the 12 DeformableSample kernel shapes (H x K) as .omc and their test vectors.
W=${KIRIN_BIREFNET_WORK:-/home/w/cann92/work/birefnet}
S=$(cd "$(dirname "$(realpath "$0")")" && pwd)
PY=${KIRIN_PYTHON_VENV:-/home/w/cann92/venv310}/bin/python
cd "$W" || exit 1
for H in 32 64 128 256; do
  for K in 1 9 49; do
    $PY "$S/deform_sample_kernel_onnx.py" "$H" "$K" "$W" > /dev/null || { echo "onnx $H $K FAILED"; continue; }
    $PY "$S/deform_sample_kernel_vectors.py" "$H" "$K" "$W" > /dev/null || { echo "vectors $H $K FAILED"; continue; }
    bash "$S/compile_kernel_atc.sh" "$W/deform_${H}_${K}.onnx" "k_${H}_${K}" \
      "feat:1,64,$H,$H;loc:1,1,$K,2,$H,$H;mod:1,1,1,$K,$H,$H"
  done
done
