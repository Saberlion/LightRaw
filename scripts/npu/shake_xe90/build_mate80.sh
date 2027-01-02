#!/bin/bash
# Build the Mate 80 level-segmented Shake Reduction NPU chain. The stock single
# graph crashes the Mate 80 NPU firmware at init; each level segment runs.
# usage: build_mate80.sh [work_dir]
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/shake_xe90
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
O=/mnt/c/workspace/LightRaw/scripts/npu/object_removal
D=${1:-/home/w/cann92/work/shake}; mkdir -p "$D/fix" && cd "$D" || exit 1
if [ ! -f shake_np_ffn.onnx ]; then
  cp /mnt/c/workspace/LightRaw/npu-models/onnx/fftformer_realblur_j_rapidraw.onnx shake.onnx
  "$PY" "$S/1_fix.py" shake.onnx shake_fix.onnx fix || exit 1
  "$PY" -c "import sys,onnx,onnxsim; sys.setrecursionlimit(200000); m,_=onnxsim.simplify(onnx.load('shake_fix.onnx')); onnx.save(m,'shake_fix_sim.onnx')" || exit 1
  "$PY" "$S/3_layernorm.py" shake_fix_sim.onnx shake_4d.onnx fix --3d-shapes 192x96 || exit 1
  "$PY" "$E/6_unshare_inits.py" shake_4d.onnx shake_np.onnx || exit 1
  "$PY" "$S/5_ffn_block_transpose.py" shake_np.onnx shake_np_ffn.onnx || exit 1
fi
mkdir -p shake_segs
"$PY" "$O/osor_unet_segment.py" shake_np_ffn.onnx shake_segs \
  --cuts 157,309,633,1445,1843,2209 --write > shake_segs/segment.log 2>&1 || { tail -20 shake_segs/segment.log; exit 1; }
for k in 0 1 2 3 4 5 6; do
  bash "$E/4_omg_compile.sh" "$D/shake_segs/unet_seg$k.onnx" "shake_seg$k" om > "$D/shake_segs/seg${k}_compile.log" 2>&1 || { tail -20 "$D/shake_segs/unet_seg$k.log"; exit 1; }
  grep -E 'omg rc|not supported in npucl store' "$D/shake_segs/seg${k}_compile.log" | head -2
done
"$PY" "$O/make_unet_plan.py" "$D/shake_segs" "$D/shake_segs/shake_plan.txt" shake_seg
