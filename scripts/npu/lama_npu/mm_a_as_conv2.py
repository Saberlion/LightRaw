"""Try the Part-2 matmul as a 1x1 Conv: channels = 2H, spatial = (C, F).

a4[c,f,h] = sum_k flat1[c,f,k] * MA[k,h]   (flat1 is [C*F, 192])
Conv: input [1, 192, 192, 49] (channels=k, h=C, w=F) -> Conv 1x1 192->96 -> [1,96,192,49]
device out -> compare with gold a reshaped to [96,192,49].

usage: mm_a_as_conv2.py <tailmicro2 dir> <out dir>"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
m = onnx.load(os.path.join(src, "mm_a.onnx"))
W = numpy_helper.to_array(m.graph.initializer[0])  # [192,96]
x = np.fromfile(os.path.join(src, "mm_a.in0.bin"), np.float32).reshape(192, 49, 192)  # [C, F, K]
xa = np.transpose(x, (2, 0, 1)).reshape(1, 192, 192, 49)  # [1, K, C, F]
w = numpy_helper.from_array(np.ascontiguousarray(W.T.reshape(96, 192, 1, 1)), "w")
g = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["y"])], "mm_a_conv2",
                      [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 192, 192, 49])],
                      [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 96, 192, 49])],
                      initializer=[w])
onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), os.path.join(out, "mm_a_conv2.onnx"))
xa.tofile(os.path.join(out, "mm_a_conv2.in0.bin"))
print("written", xa.shape, W.shape)
