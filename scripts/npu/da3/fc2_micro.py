"""Micro-benchmark on X90: the DA3 FFN fc2 shape [1369,4096] x [4096,1024]
(24 of them at 16.1 ms each in the model, ~0.71 TFLOPS; fc1 with the same FLOPs
takes 4.76 ms).  Equivalent formulations:
  base      [1369,4096] x [4096,1024]
  base3d    [1,1369,4096] x [1,4096,1024]
  trans     [1024,4096] x [4096,1369] -> Transpose -> [1369,1024]
  splitk2   2 x [1369,2048] x [2048,1024] -> Add
  splitk4   4 x [1369,1024] x [1024,1024] -> Add
  splitn2   2 x [1369,4096] x [4096,512] -> Concat
  splitn4   4 x [1369,4096] x [4096,256] -> Concat
  padm      1376 rows (pad 7 rows with zeros, MatMul, slice back)
usage: da3_fc2_micro.py <out dir>"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
M, K, N = 1369, 4096, 1024
W = (rng.standard_normal((K, N)) * 0.02).astype(np.float32)
x = rng.standard_normal((M, K)).astype(np.float32)
x.tofile(os.path.join(out, "x.bin"))
xp = np.zeros((1376, K), np.float32)
xp[:M] = x
xp.tofile(os.path.join(out, "xp.bin"))


def save(name, nodes, inits, in_shape, out_shape, in_name="x"):
    xi = helper.make_tensor_value_info(in_name, TensorProto.FLOAT, in_shape)
    yo = helper.make_tensor_value_info(nodes[-1].output[0], TensorProto.FLOAT, out_shape)
    g = helper.make_graph(nodes, name, [xi], [yo], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-da3-fc2")
    m.ir_version = 8
    onnx.save(m, os.path.join(out, name + ".onnx"))


C = lambda a, n: numpy_helper.from_array(np.ascontiguousarray(a), n)
save("base", [helper.make_node("MatMul", ["x", "w"], ["y"])], [C(W, "w")], [M, K], [M, N])
save("base3d", [helper.make_node("MatMul", ["x", "w"], ["y"])], [C(W[None], "w")], [1, M, K], [1, M, N])
save("trans", [helper.make_node("Transpose", ["x"], ["xt"], perm=[1, 0]),
               helper.make_node("MatMul", ["wt", "xt"], ["yt"]),
               helper.make_node("Transpose", ["yt"], ["y"], perm=[1, 0])],
     [C(W.T.copy(), "wt")], [M, K], [M, N])
save("padm", [helper.make_node("MatMul", ["x", "w"], ["yf"]),
              helper.make_node("Slice", ["yf", "s0", "e0", "ax"], ["y"])],
     [C(W, "w"), C(np.array([0], np.int64), "s0"), C(np.array([M], np.int64), "e0"), C(np.array([0], np.int64), "ax")],
     [1376, K], [M, N])


def splitk(k):
    nodes, inits, parts = [], [], []
    for i in range(k):
        el = K // k
        inits += [C(W[i * el:(i + 1) * el], f"w{i}"), C(np.array([i * el], np.int64), f"ks{i}"),
                  C(np.array([(i + 1) * el], np.int64), f"ke{i}"), C(np.array([1], np.int64), "ax1")]
        nodes += [helper.make_node("Slice", ["x", f"ks{i}", f"ke{i}", "ax1"], [f"xi{i}"]),
                  helper.make_node("MatMul", [f"xi{i}", f"w{i}"], [f"p{i}"])]
        parts.append(f"p{i}")
    nodes.append(helper.make_node("Add", [parts[0], parts[1]], ["s01"]))
    cur = "s01"
    for i in range(2, k):
        nodes.append(helper.make_node("Add", [cur, parts[i]], [f"s{i}"]))
        cur = f"s{i}"
    nodes[-1].output[0] = "y"
    save(f"splitk{k}", nodes, inits, [M, K], [M, N])


def splitn(n):
    nodes, inits, parts = [], [], []
    for i in range(n):
        el = N // n
        inits.append(C(W[:, i * el:(i + 1) * el], f"w{i}"))
        nodes.append(helper.make_node("MatMul", ["x", f"w{i}"], [f"p{i}"]))
        parts.append(f"p{i}")
    nodes.append(helper.make_node("Concat", parts, ["y"], axis=1))
    save(f"splitn{n}", nodes, inits, [M, K], [M, N])


splitk(2)
splitk(4)
splitn(2)
splitn(4)
print("built:", sorted(f for f in os.listdir(out) if f.endswith(".onnx")))
