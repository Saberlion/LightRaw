#!/bin/bash
# OMG compile of an ONNX file for Kirin X90 (.omc) + partition summary.
# usage: esam3dec_omg.sh <model.onnx> <output-basename-no-ext>
SDK=/home/w/cann92/sdk/cann-9.2.0
PLAT=$SDK/omg/tools/platform/kirinx90/lib64
MODEL=$1
OUT=$2
cd "$(dirname "$MODEL")" || exit 1
# The platform libcustom_op.so makes OMG's OpDefRegister free() abort for
# pure standard-operator graphs (skill step A); disable it for this run.
HAD_CUSTOM=0
if [ -f "$PLAT/libcustom_op.so" ]; then
  mv "$PLAT/libcustom_op.so" "$PLAT/libcustom_op.so.disabled"
  HAD_CUSTOM=1
fi
# shellcheck disable=SC1091
source "$SDK/set_env.sh"
"$SDK/omg/tools/tools_omg/omg" --model="$(basename "$MODEL")" --output="$OUT" \
  --framework=5 --target=omc --platform=kirinx90 > "$OUT.log" 2>&1
RC=$?
if [ "$HAD_CUSTOM" = 1 ]; then
  mv "$PLAT/libcustom_op.so.disabled" "$PLAT/libcustom_op.so"
fi
echo "omg rc=$RC"
ls -la "$OUT.omc" 2>/dev/null
grep -i 'partition type' "$OUT.log" | tail -3
echo "not supported in npucl store: $(grep -c 'not supported in npucl store' "$OUT.log")"
grep 'not supported in npucl store' "$OUT.log" | sed -E 's/.*type \[([^]]*)\].*store \[([^]]*)\].*/\1 \2/' | sort | uniq -c | sort -rn | head -12
# unique (type, node name) pairs for the rewrite work
grep 'not supported in npucl store' "$OUT.log" | sed -E 's/.*op name \[([^]]*)\] type \[([^]]*)\].*/\2 \1/' | sort -u > "$OUT.unsupported.txt"
echo "unique unsupported nodes: $(wc -l < "$OUT.unsupported.txt") -> $OUT.unsupported.txt"
grep 'partition type' "$OUT.log" | tail -1
