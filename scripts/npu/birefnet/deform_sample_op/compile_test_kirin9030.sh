#!/bin/bash
SDK=/home/w/cann92/sdk/cann-9.2.0
D=/home/w/cann92/work/deform_k9030
export ASCEND_HOME_PATH="$SDK" ASCEND_TOOLKIT_HOME="$SDK" ASCEND_OPP_PATH="$SDK/opp"
export ASCEND_CUSTOM_OPP_PATH="$D/private_opp/vendors/customize"
export PATH="/usr/bin:/bin"
export LD_LIBRARY_PATH="$D/private_opp/vendors/customize/op_api/lib:$SDK/lib64:$SDK/x86_64-linux/lib64:$SDK/x86_64-linux/devlib"
export PYTHONPATH="/mnt/c/workspace/LightRaw/tmp-npu/atc_env:$SDK/python/site-packages:/home/w/cann92/venv310/lib/python3.10/site-packages"
export ASCEND_PYTHON_EXECUTABLE="/home/w/cann92/python/bin/python3"
export PYTHONHOME="/home/w/cann92/python"
echo "=== PATH dirs exist check:"
for d in "$SDK/x86_64-linux/bin" "$SDK/compiler/bin" "$SDK/bin"; do [ -d "$d" ] && echo "OK $d" || echo "MISSING $d"; done
echo "=== libpython3.12:"
ldconfig -p 2>/dev/null | grep -i 'libpython3.12' | head -2
cd "$D" || exit 1
export LD_PRELOAD="/home/w/cann92/python/lib/libpython3.10.so:$SDK/lib64/libes_all.so:$SDK/lib64/libmmpa.so"
"$SDK/bin/atc_ext.bin" --model="$D/deform_test.onnx" --output="$D/deform_test" --framework=5 --target=omc --soc_version=Kirin9030 > compile3.log 2>&1
echo "atc rc=$?"
grep -E 'partition type|Compilation complete|ERROR|E19999|E40021|E10501|not support' compile3.log | head -8
ls -la deform_test.omc 2>&1
cp deform_test.omc /mnt/c/workspace/LightRaw/tmp-npu/deform_k9030.omc 2>/dev/null && echo copied