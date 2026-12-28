"""Space-to-depth / Patch Merging micro-benchmarks for BiRefNet on X90.

Three exactly equivalent forms of x0(y0,x0), x1(y1,x0), x2(y0,x1), x3(y1,x1)
concatenated on the channel axis:
  * six Slice nodes + Concat (the exported form)
  * NHWC->NCHW + identity 2x2 stride-2 Conv + NCHW->NHWC
  * reshape to 6-D + transpose + reshape (a pure view)
usage: space_depth_micro.py <out_dir> [HxC ...]
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
SHAPES = [(256, 96), (128, 192), (64, 384), (32, 768), (128, 96), (64, 192)]
if len(sys.argv) > 2:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in sys.argv[2:]]


def c(a, name):
    return numpy_helper.from_array(np.asarray(a), name)


def model(name, nodes, inputs, outputs, inits):
    g = helper.make_graph(nodes, name, inputs, outputs, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-space-depth")
    m.ir_version = 8
    p = os.path.join(out, name + ".onnx")
    onnx.save(m, p)
    return p


for H, C in SHAPES:
    tag = "%dx%d" % (H, C)
    x = np.random.default_rng(H * 1000 + C).standard_normal((1, H, H, C)).astype(np.float32)
    x.astype(np.float16).astype(np.float32).tofile(os.path.join(out, "x_%s.f32" % tag))
    ins = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, H, H, C])]
    outs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, H // 2, H // 2, 4 * C])]
    io64 = lambda a, n: numpy_helper.from_array(np.asarray(a, np.int64), n)
    # exported six-slice form
    nodes = []
    slice_inits = []
    for q, (dy, dx) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        sy, sx, en, ax, st = "sy%d" % q, "sx%d" % q, "en%d" % q, "ax%d" % q, "st%d" % q
        ey, ex = "ey%d" % q, "ex%d" % q
        ax2 = "ax2_%d" % q
        slice_inits += [io64([dy], sy), io64([dx], sx), io64([2**63 - 1], en), io64([1], ax), io64([2], st),
                        io64([2**63 - 1], ey), io64([2**63 - 1], ex), io64([2], ax2)]
        s0 = helper.make_node("Slice", ["x", sy, en, ax, st], ["s%d" % q])
        s1 = helper.make_node("Slice", ["s%d" % q, sx, ey, ax2, st], ["q%d" % q])
        nodes += [s0, s1]
    nodes.append(helper.make_node("Concat", ["q0", "q1", "q2", "q3"], ["y"], axis=3))
    p0 = model("sd_slice_" + tag, nodes, ins, outs, slice_inits)
    # identity 2x2 stride-2 convolution
    w = np.zeros((4 * C, C, 2, 2), np.float32)
    for q, (dy, dx) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for ch in range(C):
            w[q * C + ch, ch, dy, dx] = 1.0
    p1 = model("sd_conv_" + tag, [
        helper.make_node("Transpose", ["x"], ["xt"], perm=[0, 3, 1, 2]),
        helper.make_node("Conv", ["xt", "w"], ["yc"], strides=[2, 2], pads=[0, 0, 0, 0], group=1),
        helper.make_node("Transpose", ["yc"], ["y"], perm=[0, 2, 3, 1]),
    ], ins, outs, [c(w, "w")])
    # pure 6-D view, channel order (y-parity, x-parity)
    p2 = model("sd_view_" + tag, [
        helper.make_node("Reshape", ["x", "s6"], ["x6"]),
        helper.make_node("Transpose", ["x6"], ["xt"], perm=[0, 3, 1, 4, 2, 5]),
        helper.make_node("Reshape", ["xt", "s4"], ["y"]),
    ], ins, outs, [io64([1, H // 2, 2, H // 2, 2, C], "s6"), io64([1, H // 2, H // 2, 4 * C], "s4")])
    # ORT equivalence check on one representative shape per size
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    ys = ort.InferenceSession(p0, so, providers=["CPUExecutionProvider"]).run(["y"], {"x": x})[0]
    for name, p in (("conv", p1), ("view", p2)):
        yy = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]).run(["y"], {"x": x})[0]
        print("%s %s: maxdiff %.3e" % (tag, name, float(np.abs(ys - yy).max())))
    ys.astype(np.float16).astype(np.float32).tofile(os.path.join(out, "ref_%s.f32" % tag))
