#!/bin/bash
# Rebuild the Mate 80 ESAM3 stage5.
# Default mode "ln": rewrite the two InstanceNormalization ops as native
#   LayerNormalization over the balanced H,W view (IN_OP=layernorm), then fold the
#   head view and consecutive Reshapes. This is both faster and numerically correct
#   on device; the older ReduceMean decomposition overflows fp16 on the large
#   variance reduction and produces a wrong mask (see MATE80_PORTING.md).
# Mode "decomp": rebuild the older stage5_layout2.om from stage5_inrw.onnx (kept only
#   for A/B; it is numerically wrong on device and must not be the default).
# Every rewrite step requires bit-identical CPU ORT outputs before OMG compilation.
# usage: build_mate80_stage5.sh [stage_dir] [ln|decomp]
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
R=/mnt/c/workspace/LightRaw/scripts/npu/sam_xe90/fold_consecutive_reshapes.py
D=${1:-/home/w/cann92/work/esam3dec/stages}
MODE=${2:-ln}
if [ "$MODE" = "decomp" ]; then
  "$PY" "$S/fold_head_transpose.py" "$D/stage5_inrw.onnx" "$D/stage5_head4d.onnx" --verify || exit 1
  "$PY" "$R" "$D/stage5_head4d.onnx" "$D/stage5_layout2.onnx" --verify || exit 1
  bash "$S/4_omg_compile.sh" "$D/stage5_layout2.onnx" stage5_layout2 om > "$D/stage5_layout2_compile.log" 2>&1 || { tail -20 "$D/stage5_layout2.log"; exit 1; }
  stat -c 'stage5_layout2.om %s bytes' "$D/stage5_layout2.om"
  exit 0
fi
IN_OP=layernorm "$PY" "$S/../object_removal/rewrite_instancenorm.py" "$D/stage5.onnx" "$D/stage5_ln.onnx" check || exit 1
"$PY" "$S/fold_head_transpose.py" "$D/stage5_ln.onnx" "$D/stage5_ln_head.onnx" --verify || exit 1
"$PY" "$R" "$D/stage5_ln_head.onnx" "$D/stage5_ln_layout.onnx" --verify || exit 1
bash "$S/4_omg_compile.sh" "$D/stage5_ln_layout.onnx" stage5_ln_layout om > "$D/stage5_ln_layout_compile.log" 2>&1 || { tail -20 "$D/stage5_ln_layout.log"; exit 1; }
stat -c 'stage5_ln_layout.om %s bytes' "$D/stage5_ln_layout.om"
