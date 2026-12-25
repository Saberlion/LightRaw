"""Micro tests for the dot-product scoring MatMul on the device.
Builds shape variants of  y[b, 200, 256] . v[b, 256]  with random inputs
(A scaled like the real hs_proj output) and numpy references.
usage: mm_micro.py <out_dir>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
rng = np.random.default_rng(0)
A = (rng.standard_normal((6, 200, 256)) * 12).astype(np.float32)
v = (rng.standard_normal((6, 256)) * 1.5).astype(np.float32)
gold = np.einsum("bmk,bk->bm", A.astype(np.float64), v.astype(np.float64)).astype(np.float32)
A.tofile(out + "/mm_a.bin")
v.tofile(out + "/mm_v.bin")
gold.tofile(out + "/mm_gold.bin")
ones6 = np.ones((6, 1, 1, 1), np.int64)
ones_b = np.ones((6, 1, 256, 1), np.int64)


def save(name, nodes, inputs, inits):
    g = helper.make_graph(nodes, name, inputs, [helper.make_tensor_value_info("out", TensorProto.FLOAT, [6, 200])], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-micro")
    onnx.checker.check_model(m)
    onnx.save(m, out + "/" + name + ".onnx")


f = TensorProto.FLOAT
# m1: the current form - 4-D batched MatMul with the tiled second operand
save(
    "mm_m1",
    [
        helper.make_node("Reshape", ["a", "sa"], ["a4"]),
        helper.make_node("Reshape", ["v", "sv"], ["v4"]),
        helper.make_node("Tile", ["v4", "rep"], ["v4t"]),
        helper.make_node("MatMul", ["a4", "v4t"], ["y4"]),
        helper.make_node("Reshape", ["y4", "so"], ["out"]),
    ],
    [helper.make_tensor_value_info("a", f, [6, 200, 256]), helper.make_tensor_value_info("v", f, [6, 256])],
    [
        numpy_helper.from_array(np.array([6, 1, 200, 256], np.int64), "sa"),
        numpy_helper.from_array(np.array([1, 1, 256, 1], np.int64), "sv"),
        numpy_helper.from_array(ones_b, "rep"),
        numpy_helper.from_array(np.array([6, 200], np.int64), "so"),
    ],
)
# m2: 3-D batched MatMul
save(
    "mm_m2",
    [
        helper.make_node("Reshape", ["v", "sv"], ["v3"]),
        helper.make_node("MatMul", ["a", "v3"], ["y3"]),
        helper.make_node("Reshape", ["y3", "so"], ["out"]),
    ],
    [helper.make_tensor_value_info("a", f, [6, 200, 256]), helper.make_tensor_value_info("v", f, [6, 256])],
    [numpy_helper.from_array(np.array([6, 256, 1], np.int64), "sv"), numpy_helper.from_array(np.array([6, 200], np.int64), "so")],
)
# m3: 2-D MatMul on the flattened batch, v tiled per row
save(
    "mm_m3",
    [
        helper.make_node("Reshape", ["a", "sa"], ["a2"]),
        helper.make_node("Reshape", ["v", "sv"], ["v2"]),
        helper.make_node("Tile", ["v2", "rep"], ["v2t"]),
        helper.make_node("Mul", ["a2", "v2t"], ["p"]),
        helper.make_node("MatMul", ["p", "one"], ["y2"]),
        helper.make_node("Reshape", ["y2", "so"], ["out"]),
    ],
    [helper.make_tensor_value_info("a", f, [6, 200, 256]), helper.make_tensor_value_info("v", f, [6, 256])],
    [
        numpy_helper.from_array(np.array([1200, 256], np.int64), "sa"),
        numpy_helper.from_array(np.array([6, 256], np.int64), "sv"),
        numpy_helper.from_array(np.array([200, 1], np.int64), "rep"),
        numpy_helper.from_array(np.ones((256, 1), np.float32), "one"),
        numpy_helper.from_array(np.array([6, 200], np.int64), "so"),
    ],
)
# m4: 2-D batched MatMul written as 3-D with unit middle dims avoided
save(
    "mm_m4",
    [
        helper.make_node("Unsqueeze", ["a", "ax"], ["a3"]),
        helper.make_node("Reshape", ["v", "sv"], ["v3"]),
        helper.make_node("MatMul", ["a3", "v3"], ["y4"]),
        helper.make_node("Reshape", ["y4", "so"], ["out"]),
    ],
    [helper.make_tensor_value_info("a", f, [6, 200, 256]), helper.make_tensor_value_info("v", f, [6, 256])],
    [
        numpy_helper.from_array(np.array([1], np.int64), "ax"),
        numpy_helper.from_array(np.array([6, 1, 256, 1], np.int64), "sv"),
        numpy_helper.from_array(np.array([6, 200], np.int64), "so"),
    ],
)
print("wrote mm micro models to", out)
