"""Test whether merging the two Part-2 matmuls (a|b = flat1 @ [MA | MB]) is
more accurate than the separate N=96 matmuls on XE90.

usage: mm_ab_merge.py <tailmicro2 dir> <out dir>"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
x = np.fromfile(os.path.join(src, "mm_a.in0.bin"), np.float32).reshape(9408, 192)
ma = numpy_helper.to_array(onnx.load(os.path.join(src, "mm_a.onnx")).graph.initializer[0])
mb = numpy_helper.to_array(onnx.load(os.path.join(src, "mm_b.onnx")).graph.initializer[0])
w = np.concatenate([ma, mb], axis=1)
g = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], "mm_ab",
                      [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [9408, 192])],
                      [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [9408, 192])],
                      initializer=[numpy_helper.from_array(np.ascontiguousarray(w), "w")])
onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), os.path.join(out, "mm_ab.onnx"))
x.tofile(os.path.join(out, "mm_ab.in0.bin"))
print("mm_ab", w.shape)
# also: concatenate the three Part-2 matrices of... a wider N via repeating W? not meaningful.
# N=192 by stacking a with itself is meaningless; instead test scaling of a: x*2 @ ma/2 (same math, different magnitudes)
g2 = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], "mm_a_scale",
                       [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [9408, 192])],
                       [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [9408, 96])],
                       initializer=[numpy_helper.from_array(np.ascontiguousarray(ma * 8.0), "w")])
onnx.save(helper.make_model(g2, opset_imports=[helper.make_opsetid("", 17)]), os.path.join(out, "mm_a_w8.onnx"))
np.ascontiguousarray(x / 8.0).tofile(os.path.join(out, "mm_a_w8.in0.bin"))
