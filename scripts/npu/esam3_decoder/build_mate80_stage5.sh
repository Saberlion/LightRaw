#!/bin/bash
# Rebuild the Mate 80 ESAM3 stage5 from the rank-4 InstanceNorm-rewritten graph.
# Fold the remaining token/head view, then bypass consecutive Reshapes. Both steps
# require bit-identical CPU ORT outputs before OMG compilation.
# usage: build_mate80_stage5.sh [stage_dir]
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
R=/mnt/c/workspace/LightRaw/scripts/npu/sam_xe90/fold_consecutive_reshapes.py
D=${1:-/home/w/cann92/work/esam3dec/stages}
"$PY" "$S/fold_head_transpose.py" "$D/stage5_inrw.onnx" "$D/stage5_head4d.onnx" --verify || exit 1
"$PY" "$R" "$D/stage5_head4d.onnx" "$D/stage5_layout2.onnx" --verify || exit 1
bash "$S/4_omg_compile.sh" "$D/stage5_layout2.onnx" stage5_layout2 om > "$D/stage5_layout2_compile.log" 2>&1 || { tail -20 "$D/stage5_layout2.log"; exit 1; }
stat -c 'stage5_layout2.om %s bytes' "$D/stage5_layout2.om"
