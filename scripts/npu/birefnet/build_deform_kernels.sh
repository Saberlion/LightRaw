#!/bin/bash
# Rebuild the BiRefNet DeformableSample custom-op chain for Kirin X90:
#   1. build the AscendC op package (deform_sample_op/)
#   2. install it into $SDK/opp as vendor "customize" -- GE's ONNX parser scan
#      only looks at opp/vendors/customize/framework/onnx, so any other vendor
#      name yields "No operator plugin is registered"
#   3. compile the 12 (H x K) kernel shapes with plain ATC and write test vectors
# Run inside WSL. Outputs land in $WORK (default /home/w/cann92/work/birefnet).
set -e
SDK=${KIRIN_CANN_SDK:-/home/w/cann92/sdk/cann-9.2.0}
WORK=${KIRIN_BIREFNET_WORK:-/home/w/cann92/work/birefnet}
HERE=$(cd "$(dirname "$(realpath "$0")")" && pwd)
mkdir -p "$WORK"
cd "$HERE/deform_sample_op"
bash build.sh
./build_out/custom_opp_ubuntu_x86_64.run --quiet --install-path="$SDK/opp" > "$WORK/op_sdk_install.log" 2>&1
echo "installed into $SDK/opp/vendors/customize"
bash "$HERE/build_kernel_shapes.sh"
