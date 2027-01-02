#!/bin/bash
SDK=/home/w/cann92/sdk/cann-9.2.0
D=/home/w/cann92/work/deform_k9030
source "$SDK/set_env.sh" >/dev/null 2>&1
unset ASCEND_CUSTOM_OPP_PATH
export PATH="$SDK/compiler/bin:$SDK/x86_64-linux/bin:$SDK/bin:/home/w/cann92/venv310/bin:/usr/bin:/bin"
export PYTHONHOME=/home/w/cann92/python
export PYTHONPATH="$SDK/python/site-packages:$SDK/omg/tools/tools_ascendc/package/python:/home/w/cann92/venv310/lib/python3.10/site-packages"
export LD_LIBRARY_PATH="/home/w/cann92/python/lib:$SDK/lib64:$SDK/x86_64-linux/lib64:$SDK/x86_64-linux/devlib/linux/x86_64:$SDK/x86_64-linux/devlib:$LD_LIBRARY_PATH"
LD_PRELOAD="$SDK/lib64/libmmpa.so:$SDK/lib64/libes_all.so" bash "$D/build_out/custom_opp_ubuntu_x86_64.run" --quiet --install-path="$SDK/opp" > "$D/install_opp.log" 2>&1
echo "install rc=$?"
cd "$D" || exit 1
"$SDK/bin/atc_orig" --model="$D/deform_test.onnx" --framework=5 --target=om --soc_version=Kirin9030 --output="$D/deform_test_om" --input_shape="feat:1,64,34,34;loc:1,2,32,32;mod:1,1,32,32" > compile_orig.log 2>&1
echo "atc rc=$?"
grep -E 'E19999|E13010|E40021|E10501|partition type|Compilation complete' compile_orig.log | tail -4
ls -la deform_test_om.om 2>&1
cp deform_test_om.om /mnt/c/workspace/LightRaw/tmp-npu/deform_k9030.om 2>/dev/null && echo copied