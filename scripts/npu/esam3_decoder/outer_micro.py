"""Micro tests for the 4-D outer-sum construction on the device.
Builds two tiny models with random inputs and numpy references:
  micro_tile.onnx     : Tile(A[1,200,72,8], [1,1,72,1])            -> [1,200,5184,8]
  micro_onehot.onnx   : T(B) -> MatMul(M[72,5184]) -> T           -> [1,200,5184,8]
usage: outer_micro.py <out_dir>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
rng = np.random.default_rng(0)
A = (rng.standard_normal((1, 200, 72, 8)) * 3).astype(np.float32)
B = (rng.standard_normal((1, 200, 72, 8)) * 3).astype(np.float32)
A.tofile(out + "/micro_a.bin")
B.tofile(out + "/micro_b.bin")
np.tile(A, (1, 1, 72, 1)).astype(np.float32).tofile(out + "/micro_tile_gold.bin")
M = np.repeat(np.eye(72, dtype=np.float32), 72, axis=1)
gold = np.matmul(B.transpose(0, 1, 3, 2), M).transpose(0, 1, 3, 2)
gold.astype(np.float32).tofile(out + "/micro_onehot_gold.bin")


def model(name, nodes, inits, in_name, in_shape):
    g = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(in_name, TensorProto.FLOAT, in_shape)],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 200, 5184, 8])],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-micro")
    onnx.checker.check_model(m)
    onnx.save(m, out + "/" + name + ".onnx")


model(
    "micro_tile",
    [helper.make_node("Tile", ["a", "rep"], ["out"])],
    [numpy_helper.from_array(np.array([1, 1, 72, 1], np.int64), "rep")],
    "a",
    [1, 200, 72, 8],
)
model(
    "micro_onehot",
    [
        helper.make_node("Transpose", ["b"], ["t1"], perm=[0, 1, 3, 2]),
        helper.make_node("MatMul", ["t1", "m"], ["mm"]),
        helper.make_node("Transpose", ["mm"], ["out"], perm=[0, 1, 3, 2]),
    ],
    [numpy_helper.from_array(M, "m")],
    "b",
    [1, 200, 72, 8],
)
print("wrote micro models to", out)
