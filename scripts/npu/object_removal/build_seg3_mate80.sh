#!/bin/bash
# Build the Mate 80 NPU OSOR decoder seg3. Rank-3 [N,C,L] InstanceNorm is reduced
# with multi-stage 1-D AveragePool (kernels <=256), avoiding the broken rank-3->4
# reshape and the missing native InstanceNorm kernel.
# usage: build_seg3_mate80.sh [work_dir]
PY=/home/w/cann92/venv310/bin/python
O=/mnt/c/workspace/LightRaw/scripts/npu/object_removal
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh
W=${1:-/home/w/cann92/work/osor}
D=$W/dec_segs
mkdir -p "$D"
cd "$W" || exit 1
if [ ! -f "$D/osor_dec_seg3_orig.onnx" ]; then
  "$PY" - <<'PY'
import onnx
onnx.utils.extract_model('/home/w/cann92/work/osor/osor_decoder_fp32.onnx',
    '/home/w/cann92/work/osor/dec_segs/osor_dec_seg3_orig.onnx', ['add_11'], ['output'])
PY
fi
export IN_MEAN_OP=${IN_MEAN_OP:-avgpool1d} IN_VAR_OP=${IN_VAR_OP:-avgpool1d}
"$PY" "$O/rewrite_instancenorm.py" "$D/osor_dec_seg3_orig.onnx" "$D/osor_dec_seg3_1d.onnx" || exit 1
bash "$E" "$D/osor_dec_seg3_1d.onnx" osor_dec_seg3_1d om > "$D/seg3_1d_compile.log" 2>&1 || { tail -20 "$D/osor_dec_seg3_1d.log"; exit 1; }
grep -E 'omg rc|not supported in npucl store' "$D/seg3_1d_compile.log" | head -2
