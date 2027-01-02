#!/bin/bash
# Build the large-L InstanceNorm micro-benchmark: original + avgpool decomposition
# (IN_MEAN_OP=avgpool2 IN_VAR_OP=avgpool) + native LayerNorm (IN_OP=layernorm).
# usage: build_in_micro.sh [work_dir] [L]
PY=/home/w/cann92/venv310/bin/python
O=/mnt/c/workspace/LightRaw/scripts/npu/object_removal
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh
T=${1:-/home/w/cann92/work/osor/in_micro}
L=${2:-276480}
"$PY" "$O/make_in_micro.py" "$T" "$L" || exit 1
IN_MEAN_OP=avgpool2 IN_VAR_OP=avgpool "$PY" "$O/rewrite_instancenorm.py" "$T/in_orig.onnx" "$T/in_decomp.onnx" check || exit 1
IN_OP=layernorm "$PY" "$O/rewrite_instancenorm.py" "$T/in_orig.onnx" "$T/in_ln.onnx" check || exit 1
bash "$E" "$T/in_decomp.onnx" in_decomp om > "$T/in_decomp_compile.log" 2>&1 || { tail -10 "$T/in_decomp.log"; exit 1; }
bash "$E" "$T/in_ln.onnx" in_ln om > "$T/in_ln_compile.log" 2>&1 || { tail -10 "$T/in_ln.log"; exit 1; }
echo "built in_decomp.om / in_ln.om in $T"
