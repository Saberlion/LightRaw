#!/bin/bash
SDK=/home/w/cann92/sdk/cann-9.2.0
D=/home/w/cann92/work/deform_k9030
source "$SDK/set_env.sh" 2>/dev/null
export ASCEND_CUSTOM_OPP_PATH="$D/private_opp/vendors/customize"
export LD_LIBRARY_PATH="$D/private_opp/vendors/customize/op_api/lib:$SDK/lib64:$SDK/x86_64-linux/lib64:$SDK/x86_64-linux/devlib:$SDK/x86_64-linux/devlib/linux/x86_64:${LD_LIBRARY_PATH:-}"
export PATH="$SDK/x86_64-linux/bin:$SDK/compiler/bin:$SDK/bin:/usr/bin:/bin"
export PYTHONPATH="$SDK/python/site-packages:$SDK/omg/tools/tools_ascendc/package/python:/home/w/cann92/venv310/lib/python3.10/site-packages:${PYTHONPATH:-}"
cd "$D" || exit 1
"$SDK/bin/atc" --model="$D/deform_test.onnx" --output="$D/deform_test" --framework=5 --target=omc --soc_version=Kirin9030 > compile2.log 2>&1
echo "atc rc=$?"
grep -E 'partition type|Compilation complete|ERROR|E19999|E40021|E10501|not support' compile2.log | head -8
ls -la deform_test.omc 2>&1
cp deform_test.omc /mnt/c/workspace/LightRaw/tmp-npu/deform_k9030.omc 2>/dev/null && echo copied