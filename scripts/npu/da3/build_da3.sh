#!/bin/bash
# Rebuild the DepthAnything3 (mono-large q8, 518x518) graph for the NPU and
# compile it.  The .om file is shared by X90 and XE90 (FP32 weights).
#
# usage: build_da3.sh <orig q8 onnx> <work dir> [splitk=4] [target=om]
#   1_dqfold_sim.py    DequantizeLinear (96 int8 weights) -> fp32 initializers; onnxsim static 518^2
#   2_static_shape.py  ORT profile of every node output -> value_info (unknown dims)
#   3_rewrite.py       5D->4D attention, Erf-GELU -> tanh-GELU, fc2 split-K (0 = off)
#   4_omg_compile.sh   OMG compile
set -e
PY=${PY:-/home/w/cann92/venv310/bin/python}
S=$(dirname "$(readlink -f "$0")")
SRC=$1
D=$2
K=${3:-4}
TGT=${4:-om}
mkdir -p "$D"
cd "$D" || exit 1
echo "--- 1 dqfold + onnxsim"
$PY "$S/1_dqfold_sim.py" "$SRC" da3_sim2.onnx 2>&1 | grep -v -E 'localhost|NAT|^\s*$' | tail -n 2
echo "--- 2 static shapes"
$PY "$S/2_static_shape.py" da3_sim2.onnx da3_static.onnx 2>&1 | grep -v -E 'localhost|NAT|^\s*$' | tail -n 2
echo "--- 3 rewrites (splitk=$K)"
$PY "$S/3_rewrite.py" da3_static.onnx da3_final.onnx "$K" 2>&1 | grep -v -E 'localhost|NAT|^\s*$' | tail -n 2
# host check against the original quantized model (tanh-GELU is an approximation)
$PY "$S/check_ort.py" "$SRC" da3_final.onnx 0 2>&1 | grep -v -E 'localhost|NAT|^\s*$' | tail -n 3
echo "--- 4 compile"
bash "$S/../esam3_decoder/4_omg_compile.sh" "$D/da3_final.onnx" da3_final "$TGT" 2>&1 | grep -E 'omg rc|partition type|not supported in npucl' | sed -E 's/ not supported.*//'
ls -la "da3_final.$TGT" | awk '{print $5, $9}'
