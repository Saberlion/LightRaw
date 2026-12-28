#!/bin/bash
# End-to-end rebuild of the BiRefNet X90 NPU chain:
#   1. (optional) rebuild + install the DeformableSample op package
#   2. rewrite the original ONNX (custom op, 4-D everywhere) with a host ORT
#      numerical check against the original model
#   3. split into 6 phases + 12 kernels (chain.json)
#   4. compile kernels with ATC and phases with OMG
# Run inside WSL after the CANN env is set up (see deform_sample_op/build.sh).
# usage: build_birefnet_chain.sh [model.onnx] [host_input.f32] [--no-op-build]
set -u
HERE=$(cd "$(dirname "$(realpath "$0")")" && pwd)
W=${KIRIN_BIREFNET_WORK:-/home/w/cann92/work/birefnet}
PY=${KIRIN_PYTHON_VENV:-/home/w/cann92/venv310}/bin/python
MODEL=${1:-$W/birefnet_general_lite.onnx}
INPUT=${2:-}
[ "${1:-}" = "--no-op-build" ] || [ "${3:-}" = "--no-op-build" ] || {
  (cd "$HERE/deform_sample_op" && bash build.sh | grep -E 'rc=' | tr '\n' ' '; echo
   ./build_out/custom_opp_ubuntu_x86_64.run --quiet --install-path="${KIRIN_CANN_SDK:-/home/w/cann92/sdk/cann-9.2.0}/opp" > /tmp/op_install.log 2>&1
   echo "op install rc=$?")
}
$PY "$HERE/birefnet_deform_rewrite.py" "$MODEL" "$W/birefnet_ds.onnx" $INPUT \
  | grep -E 'flatten|round 2|host rewrite|declared|replaced|remaining|Traceback|Error'
rm -rf "$W/chain"
$PY "$HERE/birefnet_split_chain.py" "$W/birefnet_ds.onnx" "$W/chain" | grep -E 'phases|unique|cycle|Error'
# Replace the six Patch Merging groups in phase_0 with exact identity 2x2
# stride-2 convolutions. The script checks all 21 phase outputs with ORT when a
# host input is supplied (pass the same f32 image used for the chain golden).
$PY "$HERE/birefnet_patch_merging_rewrite.py" "$W/chain/phase_0.onnx" "$W/chain/phase_0_pm.onnx" ${INPUT:+--check "$INPUT"} \
  | grep -E 'rewrote|ORT |Traceback|Error'
mv "$W/chain/phase_0_pm.onnx" "$W/chain/phase_0.onnx"
# Move the 24 Swin window pads to NCHW: in BHWC the compiler maps them to the
# slow pad_dcache kernel (698.6 ms of phase_0's 1364 ms). Outputs stay identical.
$PY "$HERE/birefnet_window_pad_rewrite.py" "$W/chain/phase_0.onnx" "$W/chain/phase_0_wp.onnx" ${INPUT:+--check "$INPUT"} \
  | grep -E 'rewrote|ORT |skip|Traceback|Error|not exact'
mv "$W/chain/phase_0_wp.onnx" "$W/chain/phase_0.onnx"
bash "$HERE/build_chain.sh" "$W/chain" | grep -v -E '^w s l|localhost|NAT|^\s*$|== '
cd "$W/chain" || exit 1
for p in phase_0 phase_1 phase_2 phase_3 phase_4 phase_5; do
  if [ -f "$p.omc" ]; then
    echo "$p.omc $(stat -c %s "$p.omc") bytes, unsupported: $(grep -c 'not supported in npucl store' "$p.log"), $(grep -o 'partition type [^"]*' "$p.log" | tail -n 1)"
  else
    echo "$p FAILED: $(grep -E '^E/' "$p.log" | grep -v -E 'GetKernelbinAddr|te_fusion|TbeInitialize|InitializeTeFusion|PlugIn library|permute order|librl_search' | head -n 2 | cut -c60-220 | tr '\n' ' ')"
  fi
done
$PY "$HERE/gen_chain_runner.py" "$W/chain" input.bin out_final.bin
