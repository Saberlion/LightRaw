"""Characterise the XE90 MatMul error: dense random inputs, varied K and scale.

usage: mm_probe.py <outdir>"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)
M, N = 512, 96
for K in (24, 48, 96, 192, 384):
    x = rng.normal(0, 1, (M, K)).astype(np.float32)
    w = rng.normal(0, 1 / np.sqrt(K), (K, N)).astype(np.float32)
    name = "mm_k%d" % K
    g = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], name,
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [M, K])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])],
                          initializer=[numpy_helper.from_array(w, "w")])
    mm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(mm, os.path.join(out, name + ".onnx"))
    x.tofile(os.path.join(out, name + ".in0.bin"))
print("written", out)
