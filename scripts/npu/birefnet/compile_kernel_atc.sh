#!/bin/bash
# Plain ATC for one DeformableSample shape: compile_kernel_atc.sh <onnx> <out> "<input_shape>"
# Vendor package (vendor "customize") must be installed in $SDK/opp.
SDK=/home/w/cann92/sdk/cann-9.2.0
WORK=/home/w/cann92/work/birefnet
MODEL=$1; OUT=$2; SHAPE=$3
# shellcheck disable=SC1091
source "$SDK/set_env.sh" >/dev/null 2>&1
unset ASCEND_CUSTOM_OPP_PATH
export PATH="$SDK/compiler/bin:$SDK/x86_64-linux/bin:$SDK/bin:/home/w/cann92/venv310/bin:$PATH"
export PYTHONHOME=/home/w/cann92/python
export PYTHONPATH="$SDK/python/site-packages:$SDK/omg/tools/tools_ascendc/package/python:/home/w/cann92/venv310/lib/python3.10/site-packages"
export LD_LIBRARY_PATH="/home/w/cann92/python/lib:$SDK/x86_64-linux/devlib/linux/x86_64:$SDK/x86_64-linux/devlib:$LD_LIBRARY_PATH"
cd "$WORK" || exit 1
rm -f "$OUT.omc"
LOG="$WORK/atc_$(basename "$OUT").log"
"$SDK/bin/atc_orig" --model="$MODEL" --framework=5 --soc_version=KirinX90 --output="$OUT" \
  --input_shape="$SHAPE" > "$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -f "$OUT.omc" ]; then
  echo "$OUT.omc $(stat -c %s "$OUT.omc")"
else
  echo "$OUT FAILED rc=$rc"; grep -E 'E19999|E13010|E1[0-9]{4}|E40021' "$LOG" | tail -n 2 | cut -c1-200
fi
