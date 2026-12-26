"""More probes around the inaccurate Part-2 matmul (mm_a):
  mm_a_M512   : only the first 512 of the 9408 rows (is the error M-dependent?)
  mm_aT_b3    : the accurate but CPU-bound transposed form, as a 3-D batched matmul
  mm_a_dense  : the same weights, dense gaussian input instead of the sparse real one

usage: mm_more_probes.py <tailmicro2 dir> <out dir>"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
m = onnx.load(os.path.join(src, "mm_a.onnx"))
W = numpy_helper.to_array(m.graph.initializer[0])  # [192,96]
x = np.fromfile(os.path.join(src, "mm_a.in0.bin"), np.float32).reshape(9408, 192)


def save(name, node_inputs, graph_inputs, init_arrays, out_shape):
    g = helper.make_graph([helper.make_node("MatMul", node_inputs, ["y"])], name,
                          [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in graph_inputs],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)],
                          initializer=[numpy_helper.from_array(a, n) for n, a in init_arrays])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), os.path.join(out, name + ".onnx"))


# (a) M=512 rows only
save("mm_a_M512", ["x", "w"], [("x", [512, 192])], [("w", np.ascontiguousarray(W))], [512, 96])
np.ascontiguousarray(x[:512]).tofile(os.path.join(out, "mm_a_M512.in0.bin"))

# (b) transposed, 3-D batched: W[1,96,192] @ xT[1,192,9408]
xT = np.ascontiguousarray(x.T)[None]  # [1,192,9408]
WT = np.ascontiguousarray(W.T)[None]  # [1,96,192]
save("mm_aT_b3", ["wt", "xt"], [("xt", [1, 192, 9408])], [("wt", WT)], [1, 96, 9408])
xT.tofile(os.path.join(out, "mm_aT_b3.in0.bin"))

# (c) dense gaussian input with the same overall RMS as the real flat1
rng = np.random.default_rng(3)
xd = (rng.standard_normal(x.shape) * x.std()).astype(np.float32)
save("mm_a_dense", ["x", "w"], [("x", [9408, 192])], [("w", np.ascontiguousarray(W))], [9408, 96])
xd.tofile(os.path.join(out, "mm_a_dense.in0.bin"))
print("written: mm_a_M512, mm_aT_b3, mm_a_dense")
