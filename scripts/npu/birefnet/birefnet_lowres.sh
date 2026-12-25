#!/bin/bash
# BiRefNet low-resolution feasibility: reshape to a smaller square input and
# compare the masks with the stock 1024 model on the test photos.
# usage: birefnet_lowres.sh <size>
PY=/home/w/cann92/venv310/bin/python
S=/mnt/c/workspace/LightRaw/scripts/npu/birefnet
A=/mnt/c/workspace/LightRaw/test-assets
cd /home/w/cann92/work/birefnet || exit 1
SIZE=$1
$PY $S/birefnet_reshape.py birefnet_general_lite.onnx birefnet_$SIZE.onnx $SIZE 2>&1 | grep -v -i warn | tail -3
$PY $S/lowres_quality.py birefnet_general_lite.onnx birefnet_$SIZE.onnx $SIZE \
  $A/landscape_4096x2732_noexif.jpg $A/portrait_3264x4928_orientation6.jpg $A/landscape_4928x3264_exif.jpg 2>&1 | grep -v -i warn | grep IoU
