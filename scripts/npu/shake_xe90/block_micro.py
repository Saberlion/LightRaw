"""Micro-benchmarks closer to the real shake blocks: the LayerNorm input is an Add output that is
also consumed by the residual Add (two consumers), with the 4-D and 3-D LN forms.
usage: shake_block_micro.py <out_dir> [CpxH ...]
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
SHAPES = [(48, 384), (96, 192), (192, 96), (384, 96), (96, 384), (192, 192)]
if len(sys.argv) > 2:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in sys.argv[2:]]
rng = np.random.default_rng(20261228)
for C, H in SHAPES:
    N = H * H
    tag = "c%dx%d" % (C, H)
    x = rng.standard_normal((1, C, H, H)).astype(np.float32)
    x.astype(np.float16).astype(np.float32).tofile(os.path.join(out, "x_%s.f32" % tag))
    for form in ("res4d", "res3d", "conv4d", "conv3d"):
        # inputs a, bb (two Add operands); x = their sum is consumed by the LayerNorm
        # permute and by the residual Add, as in the real blocks
        ins = [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, C, H, H])]
        inits = [numpy_helper.from_array(np.ones(C, np.float32), "g"), numpy_helper.from_array(np.zeros(C, np.float32), "b")]
        nodes = []
        src = "a"
        ins.append(helper.make_tensor_value_info("bb", TensorProto.FLOAT, [1, C, H, H]))
        if form.startswith("conv"):
            # both residual operands come out of a convolution (as after patch-embed / downsample)
            w = (rng.standard_normal((C, C, 3, 3)) * 0.02).astype(np.float32)
            inits.append(numpy_helper.from_array(w, "w"))
            nodes.append(helper.make_node("Conv", ["a", "w"], ["ca"], pad=[1, 1, 1, 1]))
            nodes.append(helper.make_node("Conv", ["bb", "w"], ["cb"], pad=[1, 1, 1, 1]))
            nodes.append(helper.make_node("Add", ["ca", "cb"], ["x"]))
        else:
            nodes.append(helper.make_node("Add", ["a", "bb"], ["x"]))
        src = "x"
        use3d = form.endswith("3d")
        if use3d:
            inits += [numpy_helper.from_array(np.array([1, C, N], np.int64), "s3"), numpy_helper.from_array(np.array([1, C, H, H], np.int64), "s4")]
            nodes += [
                helper.make_node("Reshape", [src, "s3"], ["x3"]),
                helper.make_node("Transpose", ["x3"], ["xt"], perm=[0, 2, 1]),
                helper.make_node("LayerNormalization", ["xt", "g", "b"], ["yt"], axis=-1, epsilon=1e-5),
                helper.make_node("Transpose", ["yt"], ["y3"], perm=[0, 2, 1]),
                helper.make_node("Reshape", ["y3", "s4"], ["y"]),
            ]
        else:
            nodes += [
                helper.make_node("Transpose", [src], ["xt"], perm=[0, 2, 3, 1]),
                helper.make_node("LayerNormalization", ["xt", "g", "b"], ["yt"], axis=-1, epsilon=1e-5),
                helper.make_node("Transpose", ["yt"], ["y"], perm=[0, 3, 1, 2]),
            ]
        # residual: out = x + y   (x consumed twice, as in the real blocks)
        nodes.append(helper.make_node("Add", [src, "y"], ["z"]))
        outs = [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, C, H, H])]
        g = helper.make_graph(nodes, "%s_%s" % (form, tag), ins, outs, inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-shake-block")
        m.ir_version = 8
        p = os.path.join(out, "%s_%s.onnx" % (form, tag))
        onnx.save(m, p)
print("built", len(SHAPES) * 4)
