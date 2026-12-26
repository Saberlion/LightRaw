"""Is the BatchMatMul cube-support failure caused by fp16 (the UNet activations are
fp16, the earlier fp32 attention micro compiled NPU:1)?

Builds three fp16 micro graphs:
  f16_attn : q,k,v [1,20,576,64] fp16 -> MatMul(QK^T) -> Softmax -> MatMul(PV)
  f16_mm3d : A [1,77,2048] fp16 x W [2048,640] fp16 (3-D A, 2-D B) -> [1,77,640]
  f16_mm2d : A [1,576,1280] fp16 x W [1280,1280] fp16 (2-D control)
usage: fp16_micro_mk.py <out_dir>
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
out = sys.argv[1]
os.makedirs(out, exist_ok=True)


def save(name, nodes, inputs, inits, outs):
    g = helper.make_graph(nodes, name, inputs, outs, initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], producer_name="lr-micro")
    onnx.checker.check_model(m)
    onnx.save(m, os.path.join(out, name + ".onnx"))
    print("wrote", name)


rng = np.random.default_rng(1)

# --- fp16 attention, same shapes as u_attn1280 (heads 20, T 576, d 64)
qkv = [((rng.standard_normal((1, 20, 576, 64)) * 0.3).astype(np.float16)) for _ in range(3)]
for nm, a in zip(("q", "k", "v"), qkv):
    a.tofile(os.path.join(out, "f16_attn.in_" + nm + ".bin"))
nodes = [
    helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]),
    helper.make_node("MatMul", ["q", "kt"], ["s"]),
    helper.make_node("Softmax", ["s"], ["p"], axis=-1),
    helper.make_node("MatMul", ["p", "v"], ["out"]),
]
save("f16_attn", nodes, [helper.make_tensor_value_info(n, F16, [1, 20, 576, 64]) for n in ("q", "k", "v")], [],
     [helper.make_tensor_value_info("out", F16, [1, 20, 576, 64])])

# --- 3-D A x 2-D B (the cross-attention pe projections)
a = (rng.standard_normal((1, 77, 2048)) * 0.1).astype(np.float16)
w = (rng.standard_normal((2048, 640)) * 0.03).astype(np.float16)
a.tofile(os.path.join(out, "f16_mm3d.in0.bin"))
w.tofile(os.path.join(out, "f16_mm3d.w.bin"))
nodes = [helper.make_node("MatMul", ["a", "w"], ["out"])]
save("f16_mm3d", nodes, [helper.make_tensor_value_info("a", F16, [1, 77, 2048])],
     [numpy_helper.from_array(w, "w")], [helper.make_tensor_value_info("out", F16, [1, 77, 640])])

# --- 3-D A reshaped to 2-D, then MatMul, reshape back
nodes = [
    helper.make_node("Reshape", ["a", "sa"], ["a2"]),
    helper.make_node("MatMul", ["a2", "w"], ["o2"]),
    helper.make_node("Reshape", ["o2", "so"], ["out"]),
]
inits = [numpy_helper.from_array(w, "w"),
         numpy_helper.from_array(np.array([77, 2048], np.int64), "sa"),
         numpy_helper.from_array(np.array([1, 77, 640], np.int64), "so")]
save("f16_mm3d_r", nodes, [helper.make_tensor_value_info("a", F16, [1, 77, 2048])], inits,
     [helper.make_tensor_value_info("out", F16, [1, 77, 640])])

# --- 2-D control, fp16
a2 = (rng.standard_normal((1, 576, 1280)) * 0.1).astype(np.float16)
w2 = (rng.standard_normal((1280, 1280)) * 0.03).astype(np.float16)
a2.tofile(os.path.join(out, "f16_mm2d.in0.bin"))
w2.tofile(os.path.join(out, "f16_mm2d.w.bin"))
save("f16_mm2d", [helper.make_node("MatMul", ["a", "w"], ["out"])],
     [helper.make_tensor_value_info("a", F16, [1, 576, 1280])], [numpy_helper.from_array(w2, "w")],
     [helper.make_tensor_value_info("out", F16, [1, 576, 1280])])
