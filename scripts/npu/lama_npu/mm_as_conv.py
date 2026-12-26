"""Test whether a 1x1 Conv (channels = contraction axis) is more accurate than
the equivalent MatMul on XE90.

mm_a: x[9408,192] @ W[192,96] -> y[9408,96]
conv: x[9408,192] -> transpose [192,9408] -> reshape [1,192,1,9408]
      -> Conv 1x1 192->96 -> [1,96,1,9408] -> reshape [96,9408] -> transpose [9408,96]

usage: mm_as_conv.py <tailmicro2 dir> <out dir>"""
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
M, K = x.shape
N = W.shape[1]

shape_a = helper.make_tensor("shape_a", TensorProto.INT64, [2], [K, M])
shape_b = helper.make_tensor("shape_b", TensorProto.INT64, [4], [1, K, 1, M])
shape_c = helper.make_tensor("shape_c", TensorProto.INT64, [2], [N, M])
w = numpy_helper.from_array(W.T.reshape(N, K, 1, 1).astype(np.float32), "w")  # [N,K,1,1]
nodes = [
    helper.make_node("Transpose", ["x"], ["xt"], perm=[1, 0]),
    helper.make_node("Reshape", ["xt", "shape_b"], ["x4"]),
    helper.make_node("Conv", ["x4", "w"], ["c4"]),
    helper.make_node("Reshape", ["c4", "shape_c"], ["ct"]),
    helper.make_node("Transpose", ["ct"], ["y"], perm=[1, 0]),
]
g = helper.make_graph(nodes, "mm_a_conv",
                      [helper.make_tensor_value_info("x", TensorProto.FLOAT, [M, K])],
                      [helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])],
                      initializer=[shape_a, shape_b, shape_c, w])
mm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
onnx.save(mm, os.path.join(out, "mm_a_conv.onnx"))
x.tofile(os.path.join(out, "mm_a_conv.in0.bin"))
print("written")
