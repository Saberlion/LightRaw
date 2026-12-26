#!/bin/bash
# WSL half of an intermediate-tensor probe for an arbitrary single-input model.
# usage: generic_probe.sh <model.onnx> <input.bin> <input_shape> "<nodes-file>" [<out-dir>]
# Prepares <out-dir> (default /home/w/cann92/work/gprobe): probe.om, probe.nodes, ref.<i>.bin
S=/mnt/c/workspace/LightRaw/scripts/npu/device
MODEL=$1; INPUT=$2; SHAPE=$3; NODES=$4; W=${5:-/home/w/cann92/work/gprobe}
mkdir -p $W && cd $W || exit 1
rm -f ref.*.bin probe.*.bin probe_src.onnx.probe.onnx
cp "$MODEL" probe_src.onnx
cp "$INPUT" input.bin
bash $S/omg_probe_om.sh $W/probe_src.onnx probe "$NODES" | tail -n 2
/home/w/cann92/venv310/bin/python $S/probe_ref2.py $W/probe_src.onnx $W/input.bin "$SHAPE" $W/probe.nodes $W 2>&1 | grep -v -i warn | tail -n 1
