#!/bin/bash
SRC=/mnt/c/workspace/LightRaw/scripts/npu/birefnet/deform_sample_op
SDK=/home/w/cann92/sdk/cann-9.2.0
PY=/home/w/cann92/venv310/bin/python
D=/home/w/cann92/work/deform_k9030
bash "$SRC/build_kirin9030.sh" 2>&1 | tail -5
export ASCEND_HOME_PATH="$SDK" ASCEND_TOOLKIT_HOME="$SDK" ASCEND_OPP_PATH="$SDK/opp"
export PATH="/usr/bin:/bin"
export LD_LIBRARY_PATH="$SDK/lib64:$SDK/x86_64-linux/lib64:$SDK/x86_64-linux/devlib"
cd "$D" || exit 1
mkdir -p private_opp
LD_PRELOAD="$SDK/lib64/libmmpa.so:$SDK/lib64/libes_all.so" bash build_out/custom_opp_ubuntu_x86_64.run --quiet --install-path="$D/private_opp" > install.log 2>&1
echo "install rc=$?"
"$PY" - <<'PY'
from onnx import TensorProto, helper, save
feat=helper.make_tensor_value_info("feat",TensorProto.FLOAT16,[1,64,34,34])
loc=helper.make_tensor_value_info("loc",TensorProto.FLOAT,[1,2,32,32])
mod=helper.make_tensor_value_info("mod",TensorProto.FLOAT16,[1,1,32,32])
out=helper.make_tensor_value_info("out",TensorProto.FLOAT16,[1,64,32,32])
n=helper.make_node("DeformableSample",["feat","loc","mod"],["out"])
g=helper.make_graph([n],"deform_test",[feat,loc,mod],[out])
m=helper.make_model(g,opset_imports=[helper.make_opsetid("",11)],ir_version=6)
save(m,"deform_test.onnx"); print("onnx written")
PY
export ASCEND_CUSTOM_OPP_PATH="$D/private_opp/vendors/customize"
export LD_LIBRARY_PATH="$D/private_opp/vendors/customize/op_api/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$SRC/atc_env:$SDK/python/site-packages:/home/w/cann92/venv310/lib/python3.10/site-packages"
export ASCEND_PYTHON_EXECUTABLE="/home/w/cann92/python/bin/python3"
export PYTHONHOME="/home/w/cann92/python"
export LD_PRELOAD="/home/w/cann92/python/lib/libpython3.10.so:$SDK/lib64/libes_all.so:$SDK/lib64/libmmpa.so"
"$SDK/bin/atc_ext.bin" --model="$D/deform_test.onnx" --output="$D/deform_test" --framework=5 --target=omc --soc_version=Kirin9030 > compile4.log 2>&1
echo "atc rc=$?"
grep -E 'partition type|Compilation complete|ERROR|E19999|E90003' compile4.log | head -6
ls -la deform_test.omc 2>&1
cp deform_test.omc /mnt/c/workspace/LightRaw/tmp-npu/deform_k9030.omc 2>/dev/null && echo copied