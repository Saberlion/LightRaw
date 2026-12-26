#!/bin/bash
# Split the float SAM encoder into segments and compile each as .om (XE90).
# usage: build_chain.sh <blocks_per_segment>
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/sam_xe90
D=/home/w/cann92/work/samxe
N=${1:-3}
cd $D || exit 1
rm -rf chain_$N && mkdir -p chain_$N
$PY $S/2_split.py sam_float.onnx chain_$N $N 2>&1 | grep -v -i warn | tail -n 8
for f in chain_$N/seg_*.onnx; do
  b=$(basename $f .onnx)
  r=$(bash /mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh $D/$f $D/chain_$N/$b om 2>&1 | grep -E 'omg rc|not supported in' | tr '\n' ' ')
  echo "$b: $r size $(stat -c %s chain_$N/$b.om 2>/dev/null)"
done
