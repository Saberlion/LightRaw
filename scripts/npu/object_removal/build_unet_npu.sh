#!/bin/bash
# Build the Mate 80 NPU OSOR-SDXL UNet segments from the constant-folded fp16 graph.
# InstanceNorm default: two-stage AveragePool mean + one-stage variance. That decomposition
# overflows fp16 on the large variance reduction (see MATE80_PORTING.md); set IN_OP=layernorm
# to use native LayerNormalization over balanced H,W instead (accurate on real input).
# batch-1 3D MatMul is squeezed to 2D to avoid the LLMLoraAFusionPass crash.
# usage: build_unet_npu.sh [work_dir] [budget_mb]   ; COMPILE=1 also compiles all segments
# env: IN_OP=layernorm (native LN), UNET_SEG_DIR=<dir> (separate output dir for A/B)
PY=/home/w/cann92/venv310/bin/python
O=/mnt/c/workspace/LightRaw/scripts/npu/object_removal
W=${1:-/home/w/cann92/work/osor}
BUDGET=${2:-800}
D=$W/${UNET_SEG_DIR:-unet_npu_segs}
export IN_MEAN_OP=${IN_MEAN_OP:-avgpool2} IN_VAR_OP=${IN_VAR_OP:-avgpool}
cd "$W" || exit 1
"$PY" "$O/rewrite_instancenorm.py" unet_rw3_sim.onnx unet_sim_inrw.onnx --external > unet_full_inrw.log 2>&1 || { tail -20 unet_full_inrw.log; exit 1; }
tail -2 unet_full_inrw.log
"$PY" "$O/rewrite_batch1_matmul_2d.py" unet_sim_inrw.onnx unet_sim_npu.onnx --external > unet_full_b1mm.log 2>&1 || { tail -20 unet_full_b1mm.log; exit 1; }
tail -2 unet_full_b1mm.log
mkdir -p "$D"
"$PY" "$O/osor_unet_segment.py" unet_sim_npu.onnx "$D" --budget-mb "$BUDGET" --write > unet_npu_seg.log 2>&1 || { tail -20 unet_npu_seg.log; exit 1; }
grep -E 'budget|seg[0-9]:' unet_npu_seg.log | head -10
"$PY" "$O/make_unet_plan.py" "$D" "$D/unet_plan.txt"
if [ "${COMPILE:-0}" = "1" ]; then
  for f in "$D"/unet_seg*.onnx; do
    name=$(basename "$f" .onnx)
    src="$f"
    if [ "${UNSHARE:-0}" = "1" ]; then
      "$PY" /mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/6_unshare_inits.py "$f" "$D/${name}_u.onnx" || exit 1
      src="$D/${name}_u.onnx"
    fi
    bash /mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh "$src" "$name" om > "$D/${name}_compile.log" 2>&1 || { tail -20 "$D/$name.log"; exit 1; }
    grep -E 'omg rc|not supported in npucl store' "$D/${name}_compile.log" | head -2
  done
fi
