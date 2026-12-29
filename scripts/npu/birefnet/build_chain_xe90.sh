#!/bin/bash
# Compile the six BiRefNet phase graphs of the X90 chain (see
# build_birefnet_chain.sh) as XE90 `.om` files.  XE90 rejects `.omc`, so the
# application's chain loader falls back to `phase_*.om` of the same name when
# the `.omc` is absent; the graphs and the input order are the same, and the
# DeformableSample steps run on the host on both devices.
# usage: build_chain_xe90.sh   (run inside WSL after the X90 chain exists)
set -u
S=$(cd "$(dirname "$(realpath "$0")")" && pwd)
SRC=${KIRIN_BIREFNET_WORK:-/home/w/cann92/work/birefnet}/chain
DST=${KIRIN_BIREFNET_WORK:-/home/w/cann92/work/birefnet}/chain_xe90
[ -d "$SRC" ] || { echo "no X90 chain at $SRC (run build_birefnet_chain.sh first)"; exit 1; }
rm -rf "$DST"; mkdir -p "$DST"
cd "$DST" || exit 1
for p in phase_0 phase_1 phase_2 phase_3 phase_4 phase_5; do
  cp "$SRC/$p.onnx" .
  r=$(bash "$S/../esam3_decoder/4_omg_compile.sh" "$DST/$p.onnx" "$p" om 2>&1 | grep -E 'omg rc' | sed -E 's/ not supported.*//')
  echo "$p: $r size $(stat -c %s $p.om 2>/dev/null)"
done
cp "$SRC/chain_plan.txt" .
cat <<EOF
side-load these into <appdata>/models/birefnet-chain/ on XE90:
  $(ls "$DST"/phase_*.om "$DST/chain_plan.txt" | xargs -n1 basename | tr '\n' ' ')
EOF
