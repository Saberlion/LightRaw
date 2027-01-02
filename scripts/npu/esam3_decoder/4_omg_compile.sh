#!/bin/bash
# OMG compile of an ONNX file for Kirin X90 class devices + partition summary.
# usage: 4_omg_compile.sh <model.onnx> <output-basename> [omc|om]
#   omc (default): CANN 9.2 form-16 container - runs on X90, rejected by XE90
#                  firmware (platform form 10).
#   om:            the older container with FP32 weights (the default FP16
#                  weight dtype loses precision) - the XE90 route.
# Writes <output-basename>.omc/.om, .log and .unsupported.txt (one
# "<op type> <node name>" line per unsupported operator).
set -e
SDK=/home/w/cann92/sdk/cann-9.2.0
PLAT=$SDK/omg/tools/platform/kirinx90/lib64
MODEL=$1
OUT=$2
TARGET=${3:-omc}
EXTRA=""
if [ "$TARGET" = "om" ]; then EXTRA="--weight_data_type=${OM_WEIGHT_DTYPE:-FP32}"; fi
cd "$(dirname "$MODEL")"
HAD_CUSTOM=0
if [ -f "$PLAT/libcustom_op.so" ]; then
  mv "$PLAT/libcustom_op.so" "$PLAT/libcustom_op.so.disabled"
  HAD_CUSTOM=1
fi
# shellcheck disable=SC1091
source "$SDK/set_env.sh"
# shellcheck disable=SC2086
"$SDK/omg/tools/tools_omg/omg" --model="$(basename "$MODEL")" --output="$OUT" \
  --framework=5 --target="$TARGET" --platform=kirinx90 $EXTRA > "$OUT.log" 2>&1
RC=$?
if [ "$HAD_CUSTOM" = 1 ]; then
  mv "$PLAT/libcustom_op.so.disabled" "$PLAT/libcustom_op.so"
fi
echo "omg rc=$RC (target $TARGET)"
ls -la "$OUT.$TARGET" 2>/dev/null
grep -i 'partition type' "$OUT.log" | tail -3
echo "not supported in npucl store: $(grep -c 'not supported in npucl store' "$OUT.log")"
grep 'not supported in npucl store' "$OUT.log" | sed -E 's/.*type \[([^]]*)\].*store \[([^]]*)\].*/\1 \2/' | sort | uniq -c | sort -rn | head -12
# unique (type, node name) pairs for the rewrite work
grep 'not supported in npucl store' "$OUT.log" | sed -E 's/.*op name \[([^]]*)\] type \[([^]]*)\].*/\2 \1/' | sort -u > "$OUT.unsupported.txt"
echo "unique unsupported nodes: $(wc -l < "$OUT.unsupported.txt") -> $OUT.unsupported.txt"
