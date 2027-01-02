#!/bin/bash
# Build all 16 Mate 80 SAM global-attention chunks from the preserved full graph.
# Each extracted graph has the exact chain output contract; consecutive Reshapes
# are folded with an ORT bitwise check before OMG compilation.
# usage: build_mate80_chunks.sh [work_dir]
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/sam_xe90
E=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh
W=${1:-/home/w/cann92/work/samxe}
D=$W/mate80_chunks
mkdir -p "$D" || exit 1
for b in 2 5 8 11; do
  for c in 0 1 2 3; do
    base=$W/blk${b}_chunk${c}_chainbase.onnx
    fold=$W/blk${b}_chunk${c}_chainfold.onnx
    "$PY" "$S/extract_global_chunk.py" "$W/sam_chunk5.onnx" "$base" --block "$b" --chunk "$c" --chain-output || exit 1
    "$PY" "$S/fold_consecutive_reshapes.py" "$base" "$fold" --verify || exit 1
    name=sam_vit_b_chain_blk${b}_chunk${c}_om
    OM_WEIGHT_DTYPE=FP16 bash "$E" "$fold" "$name" om > "$D/${name}_compile.log" 2>&1 || { tail -20 "$W/$name.log"; exit 1; }
    mv "$W/$name.om" "$D/$name.om" || exit 1
    echo "$name: $(stat -c %s "$D/$name.om") bytes"
  done
done
cd "$D" || exit 1
sha256sum sam_vit_b_chain_*.om > sha256.txt || exit 1
echo "wrote $D/sha256.txt"
