#!/bin/bash
# SAM ViT-b encoder for XE90: float conversion + ORT check + golden data, then
# compile the whole graph as .om and report the compiler's op-store result.
# usage: build.sh [om|omc]
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/sam_xe90
D=/home/w/cann92/work/samxe
TARGET=${1:-om}
mkdir -p $D/fix
SRC=/mnt/c/workspace/LightRaw/src-tauri/libs/ohos/models/sam_vit_b_01ec64_encoder.onnx
cd $D || exit 1
[ -f sam.onnx ] || cp "$SRC" sam.onnx
$PY $S/1_prepare.py sam.onnx sam_float.onnx fix 2>&1 | grep -v -i warn | tail -6
ls -la sam_float.onnx fix | awk '{print $5, $9}'
bash /mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder/4_omg_compile.sh $D/sam_float.onnx sam_float $TARGET 2>&1 | grep -E 'omg rc|not supported in|partition|unique' | sort -u
head -12 sam_float.unsupported.txt 2>/dev/null
