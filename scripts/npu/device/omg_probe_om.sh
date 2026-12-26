#!/bin/bash
# Compile a probe variant of an ONNX model with extra outputs at the given
# nodes, as an .om for XE90 (the ESAM3 variant omg_probe.sh builds .omc).
# usage: omg_probe_om.sh <model.onnx> <out_basename> <"node:0;node:0;...">
# The node list is written to <out_basename>.nodes (one node per line).
set -e
SDK=/home/w/cann92/sdk/cann-9.2.0
MODEL=$1
OUT=$2
NODES="$3"
if [ -f "$NODES" ]; then NODES="$(tr -d '\r\n' < "$NODES")"; fi
cd "$(dirname "$MODEL")"
# shellcheck disable=SC1091
source "$SDK/set_env.sh"
# shellcheck disable=SC2086
"$SDK/omg/tools/tools_omg/omg" --model="$(basename "$MODEL")" --output="$OUT" --framework=5 --target=om \
  --platform=kirinx90 --weight_data_type=FP32 --out_nodes="$NODES" > "$OUT.log" 2>&1 || true
echo "$NODES" | tr ';' '\n' | sed 's/:0$//' > "$OUT.nodes"
ls -la "$OUT.om" 2>/dev/null || { echo "no om produced"; tail -n 5 "$OUT.log"; }
