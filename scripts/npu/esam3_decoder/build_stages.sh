#!/bin/bash
# Compile the XE90 decoder stages (after 9_split_stages.py) and copy the
# artifacts to the model dir under their app file names.
# usage: build_stages.sh
set -u
S=/mnt/c/workspace/LightRaw/scripts/npu/esam3_decoder
T=/home/w/cann92/work/decbase/stages
M=/mnt/c/workspace/LightRaw/src-tauri/libs/ohos/models
cd "$T" || exit 1
for k in 0 1 2 3 4 5; do
  r=$(bash "$S/4_omg_compile.sh" "$T/stage$k.onnx" stage$k om 2>&1 | grep -E 'omg rc|not supported in' | tr '\n' ' ')
  echo "stage$k: $r size $(stat -c %s stage$k.om 2>/dev/null)"
done
for k in 0 1 2 3 4 5; do cp "$T/stage$k.om" "$M/efficientsam3_ev_m_decoder_stage$k.om"; done
for k in 1 2 3 4 5; do cp "$T/glue$k.onnx" "$M/efficientsam3_ev_m_decoder_glue$k.onnx"; done
ls -la "$M" | grep decoder_ | awk '{print $5, $9}'
