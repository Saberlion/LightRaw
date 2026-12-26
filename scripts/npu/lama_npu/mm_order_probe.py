"""Does the order of the K terms matter (fp16 accumulation)?  Permute the K
axis of mm_a by the magnitude of the weight rows (ascending / descending).
The math is identical; only the order in which terms are summed changes.

usage: mm_order_probe.py <tailmicro2 dir> <out dir>"""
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
score = np.sqrt((W ** 2).sum(axis=1))
for tag, perm in (("asc", np.argsort(score)), ("desc", np.argsort(-score))):
    name = "mm_a_ord_" + tag
    g = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], name,
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [9408, 192])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [9408, 96])],
                          initializer=[numpy_helper.from_array(np.ascontiguousarray(W[perm]), "w")])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), os.path.join(out, name + ".onnx"))
    np.ascontiguousarray(x[:, perm]).tofile(os.path.join(out, name + ".in0.bin"))
    print(name, "perm head/tail", perm[:3], perm[-3:])
