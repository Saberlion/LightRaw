#!/bin/bash
# Build the X90 LaMa model (.om) from the floating-point LaMa graph with
# unshared weights (lama_xe90.onnx, see the XE90 flow in README.md).
#
#   4  ConvTranspose -> 4 phase convs + interleave        (runs on the X90 NPU)
#   10 stride-2 upsample rebuilt: zero-insert MatMul + 2 convs, row interleave
#   8  reflect Pad -> Slice + Concat
#   9  pad width Concat -> selection MatMul (last site kept as Concat)
#   11 FFC width Concats before constant MatMuls -> Transposes
#
# A host check compares the result with the previous graph (steps 4 + 8) on a
# random input, then the model is compiled as .om.
# usage: build_x90.sh <in.onnx> <out.onnx>      (writes <out>.om next to it)
PY=/home/w/cann92/venv310/bin/python
S=$(dirname "$(readlink -f "$0")")
IN=$1
OUT=$2
D=$(dirname "$(readlink -f "$IN")")
B=$(basename "$IN" .onnx)
cd "$D" || exit 1
step() { echo "--- $1"; shift; "$@" 2>&1 | grep -v -E 'localhost|NAT|^\s*$' | tail -n "${TAIL:-2}"; }
TAIL=1 step "4 convtranspose" $PY $S/4_x90_convtranspose.py "$IN" "${B}_x90ct.onnx"
TAIL=1 step "10 upsample" $PY $S/10_x90_upsample.py "${B}_x90ct.onnx" "${B}_x90up.onnx" matmul
TAIL=1 step "8 pads" $PY $S/8_x90_pad_reflect_to_concat.py "${B}_x90up.onnx" "${B}_x90pad.onnx"
TAIL=1 step "9 pad matmul" $PY $S/9_x90_pad_w_to_matmul.py "${B}_x90pad.onnx" "${B}_x90wmm.onnx" 77
TAIL=1 step "11 ffc transposes" $PY $S/11_x90_ffc_concat_to_transpose.py "${B}_x90wmm.onnx" "$OUT"
TAIL=1 step "previous graph" $PY $S/8_x90_pad_reflect_to_concat.py "${B}_x90ct.onnx" "${B}_x90prev.onnx"
step "host check vs previous graph" $PY $S/verify.py "${B}_x90prev.onnx" "$OUT"
TAIL=3 step "compile" bash $S/../esam3_decoder/4_omg_compile.sh "$(readlink -f "$OUT")" "${OUT%.onnx}" om
