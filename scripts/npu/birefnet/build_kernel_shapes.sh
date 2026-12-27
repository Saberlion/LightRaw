#!/bin/bash
# Build standalone DeformableSample kernel .omc files for the BiRefNet block
# shapes (padded feature Hp, K sample points, output H) and their test vectors.
W=${KIRIN_BIREFNET_WORK:-/home/w/cann92/work/birefnet}
S=$(cd "$(dirname "$(realpath "$0")")" && pwd)
PY=${KIRIN_PYTHON_VENV:-/home/w/cann92/venv310}/bin/python
cd "$W" || exit 1
# Hp K H as used by BiRefNet: pad 1 for K<25, pad 3 for K=49.
for H in 32 64 128 256; do
  for K in 1 9 49; do
    Hp=$((H + (K >= 25 ? 6 : 2)))
    $PY "$S/deform_sample_kernel_onnx.py" "$Hp" "$K" "$H" "$W" > /dev/null || { echo "onnx $Hp $K FAILED"; continue; }
    $PY "$S/deform_sample_kernel_vectors.py" "$Hp" "$K" "$H" "$W" > /dev/null || { echo "vectors $Hp $K FAILED"; continue; }
    bash "$S/compile_kernel_atc.sh" "$W/deform_${Hp}_${K}.onnx" "k_${Hp}_${K}" \
      "feat:1,64,$Hp,$Hp;loc:1,$((2 * K)),$H,$H;mod:1,$K,$H,$H"
  done
done
