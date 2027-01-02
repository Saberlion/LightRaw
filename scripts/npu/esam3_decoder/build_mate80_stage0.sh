#!/bin/bash
# Rebuild the Mate 80 ESAM3 stage0 from the XE90 stage graph.
# Removes XE90-only V-padding, exposes token/head 4D transposes, verifies all
# outputs bit-for-bit on CPU ORT, then compiles an FP32-weight .om.
# usage: build_mate80_stage0.sh [stage_dir]
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
D=${1:-/home/w/cann92/work/esam3dec/stages}
"$PY" "$S/revert_padv.py" "$D/stage0.onnx" "$D/stage0_nopadv.onnx" || exit 1
"$PY" "$S/fold_head_transpose.py" "$D/stage0_nopadv.onnx" "$D/stage0_head4d.onnx" --verify || exit 1
bash "$S/4_omg_compile.sh" "$D/stage0_head4d.onnx" stage0_head4d om > "$D/stage0_head4d_compile.log" 2>&1 || { tail -20 "$D/stage0_head4d.log"; exit 1; }
stat -c 'stage0_head4d.om %s bytes' "$D/stage0_head4d.om"
