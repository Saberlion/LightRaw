#!/bin/bash
# Rebuild a shake segment with the gain-Mul rewrite: the gated-FFN broadcast
# Mul(x[1152,144,80], gain[1152,1,80]) is unsupported on Mate 80 (CPU island ->
# >9 NPUCL partitions -> whole-segment CPUCL rollback). Expanding gain with Tile to
# a same-shape Mul keeps it on NPU. seg3 benefits (CPUCL ~6.6s -> NPU ~0.7s); seg4
# does NOT (its ~1GB folded-constant model restore outweighs the NPU gain).
# Prereq: build_mate80.sh produced work/shake/shake_segs/unet_seg{K}.onnx.
# usage: build_mate80_seggain.sh [seg_index] [work_dir]   (default seg 3)
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/shake_xe90
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
K=${1:-3}
D=${2:-/home/w/cann92/work/shake}/shake_segs
"$PY" "$S/shake_gain_mul_rewrite.py" "$D/unet_seg$K.onnx" "$D/shake_seg${K}_gain.onnx" --verify || exit 1
"$PY" "$E/6_unshare_inits.py" "$D/shake_seg${K}_gain.onnx" "$D/shake_seg${K}_gain_u.onnx" || exit 1
bash "$E/4_omg_compile.sh" "$D/shake_seg${K}_gain_u.onnx" "shake_seg${K}_gain" om > "$D/shake_seg${K}_gain_compile.log" 2>&1 || { tail -20 "$D/shake_seg${K}_gain.log"; exit 1; }
echo "shake_seg${K}_gain.om size=$(stat -c %s "$D/shake_seg${K}_gain.om" 2>/dev/null)"
