#!/bin/bash
# Compile every micro model of a directory as .om (XE90) and stage inputs.
# usage: micro_compile.sh <dir with *.onnx and *.in*.bin / *.gold*.bin>
PY=/home/w/cann92/venv310/bin/python
D=$1
cd "$D" || exit 1
for f in *.onnx; do
  b=$(basename "$f" .onnx)
  case "$b" in *_probe*) continue ;; esac
  r=$(bash /mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh "$D/$f" "$b" om 2>&1 | grep -E 'omg rc' | tr -d '\n')
  echo "$b: $r size $(stat -c %s "$b.om" 2>/dev/null)"
done
