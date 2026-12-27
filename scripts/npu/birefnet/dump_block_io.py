"""Dump one DeformableSample block's kernel inputs and reference output from the host
stub model, so a kernel .omc can be tested in isolation with exact inputs.
usage: dump_block_io.py <stub.onnx> <input.f32> <block_prefix> <out_dir>
Writes feat.f16, loc.f32, mod.f16, ref.f16 and prints the shapes.
"""
import sys
import numpy as np
import onnx
import onnxruntime as ort

stub, xfile, p, out_dir = sys.argv[1:5]
names = [p + "Pad_output_0", p + "Add4d_output_0", p + "Mul_output_0", p + "ds_out_f16"]
# the kernel consumes the fp16 casts, not Pad/Mul directly; emulate them exactly
cast_feat, cast_mod = p + "ds_feat_f16", p + "ds_mod_f16"
m = onnx.load(stub, load_external_data=False)
for n in names + [cast_feat, cast_mod]:
    m.graph.output.append(onnx.helper.make_empty_tensor_value_info(n))
opt = ort.SessionOptions()
opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(m.SerializeToString(), opt, providers=["CPUExecutionProvider"])
x = np.fromfile(xfile, dtype=np.float32).reshape(1, 3, 1024, 1024)
vals = dict(zip(names + [cast_feat, cast_mod], sess.run(names + [cast_feat, cast_mod], {m.graph.input[0].name: x})))
vals[cast_feat].astype(np.float16).tofile(out_dir + "/feat.f16")
np.ascontiguousarray(vals[p + "Add4d_output_0"], dtype=np.float32).tofile(out_dir + "/loc.f32")
vals[cast_mod].astype(np.float16).tofile(out_dir + "/mod.f16")
vals[p + "ds_out_f16"].astype(np.float16).tofile(out_dir + "/ref.f16")
for k in (cast_feat, p + "Add4d_output_0", cast_mod, p + "ds_out_f16"):
    print(k.split("/dec_att/")[1], vals[k].shape, vals[k].dtype)
