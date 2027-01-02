#!/bin/bash
# Optimize the seven Mate 80 shake segments: decompose LayerNorm with MatMul-ones,
# expand dynamic NHWC mean/inv-std via MatMul with a ones row, then unshare every
# initializer use before OMG (required for correct device output).
# Prereq: build_mate80.sh has produced work/shake/shake_segs/unet_seg{0..6}.onnx.
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/shake_xe90
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
O=/mnt/c/workspace/LightRaw/scripts/npu/object_removal
D=${1:-/home/w/cann92/work/shake}/shake_segs
for k in 0 1 2 3 4 5 6; do
  "$PY" "$S/7_layernorm_matmulones.py" "$D/unet_seg$k.onnx" "$D/shake_opt${k}_ln.onnx" || exit 1
  "$PY" "$E/6_unshare_inits.py" "$D/shake_opt${k}_ln.onnx" "$D/shake_opt$k.onnx" || exit 1
  bash "$E/4_omg_compile.sh" "$D/shake_opt$k.onnx" "shake_opt$k" om > "$D/shake_opt${k}_compile.log" 2>&1 || { tail -20 "$D/shake_opt$k.log"; exit 1; }
  echo "seg$k $(grep -E 'omg rc' "$D/shake_opt${k}_compile.log" | head -1) size=$(stat -c %s "$D/shake_opt$k.om" 2>/dev/null)"
done
"$PY" "$O/make_unet_plan.py" "$D" "$D/shake_opt_plan.txt" shake_opt
