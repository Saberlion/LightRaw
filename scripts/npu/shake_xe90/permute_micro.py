"""Micro-benchmarks: channel-last permute formulations used by the shake LayerNorm rewrite.
usage: shake_permute_mk.py <out_dir>
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(20261228)


def save(name, inputs, outputs, nodes, inits):
    g = helper.make_graph(nodes, name, inputs, outputs, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-shake-permute")
    m.ir_version = 8
    p = os.path.join(out, name + ".onnx")
    onnx.save(m, p)
    return p


SHAPES = [(192, 96), (48, 384), (96, 192), (384, 96), (96, 384), (192, 192)]
if len(sys.argv) > 2:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in sys.argv[2:]]
for C, H in SHAPES:
    tag = "c%dx%d" % (C, H)
    N = H * H
    x = rng.standard_normal((1, C, H, H)).astype(np.float32)
    x.astype(np.float16).astype(np.float32).tofile(os.path.join(out, "x_%s.f32" % tag))
    xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, H, H])
    yo = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, C, H, H])
    c = lambda a, n: numpy_helper.from_array(np.asarray(a), n)
    g = np.ones(C, np.float32)
    b = np.zeros(C, np.float32)
    # LN round trips, all equivalent to a channel-wise LayerNorm on x
    save("ln4d_" + tag, [xi], [yo], [
        helper.make_node("Transpose", ["x"], ["xt"], perm=[0, 2, 3, 1]),
        helper.make_node("LayerNormalization", ["xt", "g", "b"], ["yt"], axis=3, epsilon=1e-5),
        helper.make_node("Transpose", ["yt"], ["y"], perm=[0, 3, 1, 2]),
    ], [c(g, "g"), c(b, "b")])
    save("ln3d_" + tag, [xi], [yo], [
        helper.make_node("Reshape", ["x", "s3"], ["x3"]),
        helper.make_node("Transpose", ["x3"], ["xt"], perm=[0, 2, 1]),
        helper.make_node("LayerNormalization", ["xt", "g", "b"], ["yt"], axis=2, epsilon=1e-5),
        helper.make_node("Transpose", ["yt"], ["y3"], perm=[0, 2, 1]),
        helper.make_node("Reshape", ["y3", "s4"], ["y"]),
    ], [c(g, "g"), c(b, "b"), c([1, C, N], "s3"), c([1, C, H, H], "s4")])
    save("ln2d_" + tag, [xi], [yo], [
        helper.make_node("Reshape", ["x", "s2"], ["x2"]),
        helper.make_node("Transpose", ["x2"], ["xt"], perm=[1, 0]),
        helper.make_node("LayerNormalization", ["xt", "g", "b"], ["yt"], axis=1, epsilon=1e-5),
        helper.make_node("Transpose", ["yt"], ["y2"], perm=[1, 0]),
        helper.make_node("Reshape", ["y2", "s4"], ["y"]),
    ], [c(g, "g"), c(b, "b"), c([C, N], "s2"), c([1, C, H, H], "s4")])
    # permute only
    save("pm4d_" + tag, [xi], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, H, H, C])], [
        helper.make_node("Transpose", ["x"], ["y"], perm=[0, 2, 3, 1])], [])
    save("pm3d_" + tag, [xi], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, H, H, C])], [
        helper.make_node("Reshape", ["x", "s3"], ["x3"]),
        helper.make_node("Transpose", ["x3"], ["xt"], perm=[0, 2, 1]),
        helper.make_node("Reshape", ["xt", "s5"], ["y"])], [c([1, C, N], "s3"), c([1, H, H, C], "s5")])
    # ORT check of equivalence
    for n in ("ln4d_", "ln3d_", "ln2d_"):
        sess = ort.InferenceSession(os.path.join(out, n + tag + ".onnx"), providers=["CPUExecutionProvider"])
        y = sess.run(["y"], {"x": x})[0]
        print(n + tag, y.shape, "mean %.5f std %.5f" % (y.mean(), y.std()))
