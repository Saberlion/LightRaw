#!/bin/bash
# Externalize duplicated seg3 reduction tables as runtime inputs and compile.
PY=/home/w/cann92/venv310/bin/python
O=/mnt/c/workspace/LightRaw/scripts/npu/object_removal
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh
D=${1:-/home/w/cann92/work/osor/dec_segs}
"$PY" "$O/externalize_duplicate_inits.py" "$D/osor_dec_seg3_1d.onnx" "$D/osor_dec_seg3_wi.onnx" || exit 1
bash "$E" "$D/osor_dec_seg3_wi.onnx" osor_dec_seg3_wi om > "$D/osor_dec_seg3_wi_compile.log" 2>&1 || { tail -20 "$D/osor_dec_seg3_wi.log"; exit 1; }
stat -c 'osor_dec_seg3_wi.om %s bytes' "$D/osor_dec_seg3_wi.om"
