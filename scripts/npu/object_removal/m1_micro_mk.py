"""Is a MatMul with M=1 unsupported on the npucl (cube) route, and does padding
the batch dim to 16 (Concat zeros + MatMul + Split) avoid it?

Builds fp16 micro models in <out_dir>:
  m1_plain : A [1,2816] x W [2816,1280] -> out [1,1280]
  m1_pad16 : concat(A, zeros[15,2816]) -> MatMul -> Split axis0 [1,15] -> out [1,1280]
  m16_plain: A [16,2816] x W -> out [16,1280]   (control: is M=16 fine on its own)
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)
W = (rng.standard_normal((2816, 1280)) * 0.02).astype(np.float16)
A = (rng.standard_normal((1, 2816)) * 0.1).astype(np.float16)
A.tofile(os.path.join(out, "m1_plain.in0.bin"))
A.tofile(os.path.join(out, "m1_pad16.in0.bin"))
A16 = (rng.standard_normal((16, 2816)) * 0.1).astype(np.float16)
A16.tofile(os.path.join(out, "m16_plain.in0.bin"))


def save(name, nodes, inputs, inits, outs):
    g = helper.make_graph(nodes, name, inputs, outs, initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    onnx.checker.check_model(m)
    onnx.save(m, os.path.join(out, name + ".onnx"))
    print("wrote", name)


save("m1_plain", [helper.make_node("MatMul", ["a", "w"], ["out"])],
     [helper.make_tensor_value_info("a", F16, [1, 2816])], [numpy_helper.from_array(W, "w")],
     [helper.make_tensor_value_info("out", F16, [1, 1280])])

zeros = np.zeros((15, 2816), np.float16)
nodes = [
    helper.make_node("Concat", ["a", "z"], ["ap"], axis=0),
    helper.make_node("MatMul", ["ap", "w"], ["mm"]),
    helper.make_node("Split", ["mm", "sizes"], ["out", "dropped"], axis=0),
]
inits = [numpy_helper.from_array(W, "w"), numpy_helper.from_array(zeros, "z"),
         numpy_helper.from_array(np.array([1, 15], np.int64), "sizes")]
save("m1_pad16", nodes, [helper.make_tensor_value_info("a", F16, [1, 2816])], inits,
     [helper.make_tensor_value_info("out", F16, [1, 1280])])

save("m16_plain", [helper.make_node("MatMul", ["a", "w"], ["out"])],
     [helper.make_tensor_value_info("a", F16, [16, 2816])], [numpy_helper.from_array(W, "w")],
     [helper.make_tensor_value_info("out", F16, [16, 1280])])
