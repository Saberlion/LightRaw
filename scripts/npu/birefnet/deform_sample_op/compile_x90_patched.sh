#!/bin/bash
SDK=/home/w/cann92/sdk/cann-9.2.0
SRC=/mnt/c/workspace/LightRaw/scripts/npu/birefnet/deform_sample_op
PY=/home/w/cann92/venv310/bin/python
D=/home/w/cann92/work/deform_x90_orig
rm -rf "$D"; mkdir -p "$D"; cd "$D" || exit 1
source "$SDK/set_env.sh" >/dev/null 2>&1
unset ASCEND_CUSTOM_OPP_PATH
export PATH="$SDK/compiler/bin:$SDK/x86_64-linux/bin:$SDK/bin:/home/w/cann92/venv310/bin:/usr/bin:/bin"
export PYTHONHOME=/home/w/cann92/python
export PYTHONPATH="$SDK/python/site-packages:$SDK/omg/tools/tools_ascendc/package/python:/home/w/cann92/venv310/lib/python3.10/site-packages"
export LD_LIBRARY_PATH="/home/w/cann92/python/lib:$SDK/lib64:$SDK/x86_64-linux/lib64:$SDK/x86_64-linux/devlib/linux/x86_64:$SDK/x86_64-linux/devlib:$LD_LIBRARY_PATH"
LD_PRELOAD="$SDK/lib64/libmmpa.so:$SDK/lib64/libes_all.so" bash "$SRC/build_out/custom_opp_ubuntu_x86_64.run" --quiet --install-path="$SDK/opp" > install.log 2>&1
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
"$SDK/bin/atc_orig" --model="$D/deform_test.onnx" --framework=5 --soc_version=KirinX90 --output="$D/deform_x90" --input_shape="feat:1,64,34,34;loc:1,2,32,32;mod:1,1,32,32" > compile.log 2>&1
echo "atc rc=$?"; ls -la deform_x90.omc 2>&1
"$PY" - <<'PY'
import re
d=bytearray(open('deform_x90.omc','rb').read())
print('form@8',int.from_bytes(d[8:12],'big'))
cnt=0
for pat in [b'\x00\x00\x00\x0a', b'\x00\x00\x00\x10']:
    for m in re.finditer(pat, d):
        off=m.start()
        if off==8: continue
        d[off:off+4]=(14).to_bytes(4,'big'); cnt+=1
open('/mnt/c/workspace/LightRaw/tmp-npu/deform_x90_p14.omc','wb').write(d)
print('patched',cnt,'platform fields ->14')
PY