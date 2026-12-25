#!/bin/bash
# Compile a probe variant of an ONNX model: extra outputs at the given nodes.
# usage: omg_probe.sh <model.onnx> <out_basename> <nodes-file|"node:0;node:0;...">
# The node list is written to <out_basename>.nodes (one node per line, same
# order) so the host can pair device outputs with ORT references.
set -e
SDK=/home/w/cann92/sdk/cann-9.2.0
PLAT=$SDK/omg/tools/platform/kirinx90/lib64
MODEL=$1
OUT=$2
NODES=$3
if [ -f "$NODES" ]; then NODES="$(tr -d '\r\n' < "$NODES")"; fi
cd "$(dirname "$MODEL")"
HAD_CUSTOM=0
if [ -f "$PLAT/libcustom_op.so" ]; then
  mv "$PLAT/libcustom_op.so" "$PLAT/libcustom_op.so.disabled"; HAD_CUSTOM=1
fi
# shellcheck disable=SC1091
source "$SDK/set_env.sh"
# shellcheck disable=SC2086
"$SDK/omg/tools/tools_omg/omg" --model="$(basename "$MODEL")" --output="$OUT" --framework=5 --target=omc \
  --platform=kirinx90 --out_nodes="$NODES" > "$OUT.log" 2>&1 || true
if [ "$HAD_CUSTOM" = 1 ]; then mv "$PLAT/libcustom_op.so.disabled" "$PLAT/libcustom_op.so"; fi
echo "$NODES" | tr ';' '\n' | sed 's/:0$//' > "$OUT.nodes"
ls -la "$OUT.omc" 2>/dev/null || echo "no omc produced"
grep -i 'partition type' "$OUT.log" | tail -1 | cut -c1-160
grep -c 'not supported in npucl store' "$OUT.log" | sed 's/^/not supported: /'
