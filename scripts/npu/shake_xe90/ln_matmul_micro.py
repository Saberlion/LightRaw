"""Micro-benchmark: channel-wise LayerNorm without any transpose.

The statistics over the channel axis are computed as a matrix product with a ones
vector (mean = (1/C) * ones[1,C] @ x[C,N], and the same on x*x), followed by row/column
broadcast elementwise ops on x viewed as [C, N].  No Transpose is involved.

usage: ln_matmul_micro.py <out_dir> [CpxH ...]
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
SHAPES = [(48, 384), (192, 96), (96, 192), (384, 96), (96, 384), (192, 192)]
if len(sys.argv) > 2:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in sys.argv[2:]]
rng = np.random.default_rng(20261228)
for C, H in SHAPES:
    N = H * H
    tag = "c%dx%d" % (C, H)
    x = (rng.standard_normal((1, C, H, H)) * 3.0).astype(np.float32)
    x.astype(np.float16).astype(np.float32).tofile(os.path.join(out, "x_%s.f32" % tag))
    g = (rng.standard_normal(C) * 0.5 + 1).astype(np.float32)
    b = rng.standard_normal(C).astype(np.float32)
    c = lambda a, n: numpy_helper.from_array(np.asarray(a, np.float32), n)
    ci = lambda a, n: numpy_helper.from_array(np.asarray(a, np.int64), n)
    ins = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, H, H])]
    outs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, C, H, H])]
    inits = [c(np.full((1, C), 1.0 / C), "onesc"), c(g.reshape(C, 1), "g"), c(b.reshape(C, 1), "b"),
             c([1e-5], "eps"), ci([C, N], "s2"), ci([1, C, H, H], "s4")]
    nodes = [
        helper.make_node("Reshape", ["x", "s2"], ["x2"]),                       # [C, N]
        helper.make_node("Gemm", ["onesc", "x2"], ["mean"], alpha=1.0, beta=0.0, transA=0, transB=0),  # [1, N]
        helper.make_node("Mul", ["x2", "x2"], ["sq"]),
        helper.make_node("Gemm", ["onesc", "sq"], ["msq"]),                     # [1, N]
        helper.make_node("Mul", ["mean", "mean"], ["m2"]),
        helper.make_node("Sub", ["msq", "m2"], ["var"]),
        helper.make_node("Add", ["var", "eps"], ["ve"]),
        helper.make_node("Sqrt", ["ve"], ["std"]),
        helper.make_node("Sub", ["x2", "mean"], ["xc"]),                        # [C,N] - [1,N]
        helper.make_node("Div", ["xc", "std"], ["xn"]),
        helper.make_node("Mul", ["xn", "g"], ["xg"]),                           # * [C,1]
        helper.make_node("Add", ["xg", "b"], ["y2"]),
        helper.make_node("Reshape", ["y2", "s4"], ["y"]),
    ]
    m = helper.make_model(helper.make_graph(nodes, "lnmm_" + tag, ins, outs, inits),
                          opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-shake-lnmm")
    m.ir_version = 8
    onnx.save(m, os.path.join(out, "lnmm_%s.onnx" % tag))
    # reference: LayerNormalization over the channel axis via the transpose form
    ref = helper.make_graph([
        helper.make_node("Transpose", ["x"], ["xt"], perm=[0, 2, 3, 1]),
        helper.make_node("LayerNormalization", ["xt", "g1", "b1"], ["yt"], axis=3, epsilon=1e-5),
        helper.make_node("Transpose", ["yt"], ["y"], perm=[0, 3, 1, 2]),
    ], "lnref_" + tag, ins, outs, [c(g, "g1"), c(b, "b1")])
    mr = helper.make_model(ref, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-shake-lnref")
    mr.ir_version = 8
    pr = os.path.join(out, "lnref_%s.onnx" % tag)
    onnx.save(mr, pr)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    y = ort.InferenceSession(os.path.join(out, "lnmm_%s.onnx" % tag), so, providers=["CPUExecutionProvider"]).run(["y"], {"x": x})[0]
    yr = ort.InferenceSession(pr, so, providers=["CPUExecutionProvider"]).run(["y"], {"x": x})[0]
    print("%s: ORT matmul-LN vs LayerNormalization: maxdiff %.2e" % (tag, float(np.abs(y - yr).max())))
    yr.astype(np.float16).astype(np.float32).tofile(os.path.join(out, "ref_%s.f32" % tag))
