#!/bin/bash
# Mate 80 LaMa hybrid: keep the X90 Pad/FFC rewrites (steps 8/9/11) but use the
# native ConvTranspose/upsample (skip steps 4/10, which exist only because X90's
# ConvTranspose is slow; Mate 80 runs it natively ~36ms). Regenerates the XE90
# float graph (steps 1-4) from lama_fp16.onnx first.
# usage: build_m80_hybrid.sh <lama_fp16.onnx> <work_dir>
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/lama_npu
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
IN=$1
D=${2:-/home/w/cann92/work/lama}
mkdir -p "$D"; cd "$D" || exit 1
cp -f "$IN" lama_fp16.onnx
"$PY" "$S/1_static.py" lama_fp16.onnx lama_s768.onnx || exit 1
"$PY" "$S/2_ffc_rewrite.py" lama_s768.onnx lama_ffc.onnx || exit 1
"$PY" "$S/3_rescale.py" lama_ffc.onnx lama_rs.onnx || exit 1
"$PY" "$E/6_unshare_inits.py" lama_rs.onnx lama_xe90.onnx || exit 1
"$PY" "$S/8_x90_pad_reflect_to_concat.py" lama_xe90.onnx lama_m80pad.onnx || exit 1
"$PY" "$S/9_x90_pad_w_to_matmul.py" lama_m80pad.onnx lama_m80wmm.onnx 77 || exit 1
"$PY" "$S/11_x90_ffc_concat_to_transpose.py" lama_m80wmm.onnx lama_m80.onnx || exit 1
bash "$E/4_omg_compile.sh" "$D/lama_m80.onnx" lama_m80 om > "$D/lama_m80_compile.log" 2>&1 || { tail -20 "$D/lama_m80.log"; exit 1; }
echo "lama_m80.om size=$(stat -c %s "$D/lama_m80.om" 2>/dev/null)"
