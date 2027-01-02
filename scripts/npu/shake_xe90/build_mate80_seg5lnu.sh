#!/bin/bash
# Rebuild the validated Mate 80 shake seg5 LN-unshared variant (shake_seg5_lnu.om).
# Decompose LayerNorm with MatMul-ones, then unshare every initializer use (required:
# the shared-initializer version shake_seg5_ln.om misexecutes on device, cos ~0.07).
# The unshared variant is device-correct (cos 0.9999647 vs original seg5) and ~1.8s
# vs ~7.7s. Prereq: build_mate80.sh produced work/shake/shake_segs/unet_seg5.onnx.
# usage: build_mate80_seg5lnu.sh [work_dir]
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/shake_xe90
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
D=${1:-/home/w/cann92/work/shake}/shake_segs
"$PY" "$S/7_layernorm_matmulones.py" "$D/unet_seg5.onnx" "$D/shake_seg5_lnu_ln.onnx" || exit 1
"$PY" "$E/6_unshare_inits.py" "$D/shake_seg5_lnu_ln.onnx" "$D/shake_seg5_lnu.onnx" || exit 1
bash "$E/4_omg_compile.sh" "$D/shake_seg5_lnu.onnx" shake_seg5_lnu om > "$D/seg5_lnu_compile.log" 2>&1 || { tail -20 "$D/shake_seg5_lnu.log"; exit 1; }
echo "shake_seg5_lnu.om size=$(stat -c %s "$D/shake_seg5_lnu.om" 2>/dev/null)"
