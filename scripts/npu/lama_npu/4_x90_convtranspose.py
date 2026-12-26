"""LaMa for X90: replace the decoder's ConvTranspose (stride 2, k 3, pads 1,
output_padding 1) — which fails on the X90 NPU with
`executor_convTranspose_fp16_tiling1_cutHW_fp16out_filterL0` (err 0x56060020) —
by an equivalent pixel-shuffle formulation that only uses Conv (1x1, 1x2, 2x1,
2x2) and 4-D Reshape/Concat.

ConvTranspose with stride 2, k=3, pads=1, output_padding=1:
    y[2i+ph, 2j+pw] = sum_{a,b} x[i+..., j+...] * w[...]
The four output parities are:
    ph=0:  only dy=1 from row i
    ph=1:  dy=2 from row i  +  dy=0 from row i+1
    pw=0:  only dx=1
    pw=1:  dx=2 from col j  +  dx=0 from col j+1
Each parity becomes a small Conv on x (weights are the transposed ConvTranspose
kernel, picked per tap), then the four parity results are interleaved.

usage: 4_x90_convtranspose.py <in.onnx> <out.onnx>"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
          for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
inits = {i.name: i for i in m.graph.initializer}
new_nodes, new_inits = [], []
count = 0

for n in m.graph.node:
    if n.op_type != "ConvTranspose":
        new_nodes.append(n)
        continue
    attr = {a.name: helper.get_attribute_value(a) for a in n.attribute}
    assert attr["strides"] == [2, 2] and attr["pads"] == [1, 1, 1, 1]
    assert attr.get("output_padding", [0, 0]) == [1, 1] and attr.get("group", 1) == 1
    assert attr.get("dilations", [1, 1]) == [1, 1]
    x, wname = n.input[0], n.input[1]
    bname = n.input[2] if len(n.input) > 2 else None
    W = numpy_helper.to_array(inits[wname]).astype(np.float32)  # [Cin, Cout, 3, 3]
    Cin, Cout = W.shape[0], W.shape[1]
    tag = "x90ct_%d" % count
    count += 1

    # build the four parity kernels explicitly
    k00 = np.transpose(W[:, :, 1:2, 1:2], (1, 0, 2, 3))                    # [Cout,Cin,1,1] (dy1,dx1)
    k01 = np.zeros((Cout, Cin, 1, 2), np.float32)                            # pw=1: dx=2 @ j, dx=0 @ j+1
    k01[:, :, 0, 0] = W[:, :, 1, 2].T
    k01[:, :, 0, 1] = W[:, :, 1, 0].T
    k10 = np.zeros((Cout, Cin, 2, 1), np.float32)                            # ph=1: dy=2 @ i, dy=0 @ i+1
    k10[:, :, 0, 0] = W[:, :, 2, 1].T
    k10[:, :, 1, 0] = W[:, :, 0, 1].T
    k11 = np.zeros((Cout, Cin, 2, 2), np.float32)                            # all four combos
    k11[:, :, 0, 0] = W[:, :, 2, 2].T
    k11[:, :, 0, 1] = W[:, :, 2, 0].T
    k11[:, :, 1, 0] = W[:, :, 0, 2].T
    k11[:, :, 1, 1] = W[:, :, 0, 0].T

    def add_init(suffix, arr):
        nm = tag + "_" + suffix
        new_inits.append(numpy_helper.from_array(np.ascontiguousarray(arr, np.float32), nm))
        return nm

    convs = [
        ("00", k00, [0, 0, 0, 0]),
        ("01", k01, [0, 0, 0, 1]),
        ("10", k10, [0, 0, 1, 0]),
        ("11", k11, [0, 0, 1, 1]),
    ]
    for suf, k, pads in convs:
        wn = add_init("w" + suf, k)
        ins = [x, wn] + ([bname] if bname else [])
        new_nodes.append(helper.make_node("Conv", ins, [tag + "_c" + suf], name=tag + "_conv" + suf, pads=pads))

    N, _, H, Wd = shapes[n.input[0]]
    C = Cout
    if os.environ.get("CT_D2S") == "1":
        # concat the four parity results and let DepthToSpace (DCR) interleave them
        new_nodes.append(helper.make_node("Concat", [tag + "_c00", tag + "_c01", tag + "_c10", tag + "_c11"],
                                          [tag + "_cat"], name=tag + "_catall", axis=1))
        new_nodes.append(helper.make_node("DepthToSpace", [tag + "_cat"], [n.output[0]],
                                          name=tag + "_d2s", blocksize=2, mode="DCR"))
        continue
    # interleave W within each row parity: [N,C,H,W] -> [N*C,H,W,1] concat axis 3 -> [N*C,H,W,2] -> [N,C,H,2W]
    for ph in ("0", "1"):
        a, b = tag + "_c" + ph + "0", tag + "_c" + ph + "1"
        for t in (a, b):
            s = numpy_helper.from_array(np.array([N * C, H, Wd, 1], np.int64), tag + "_rs_" + t[-2:])
            new_inits.append(s)
            new_nodes.append(helper.make_node("Reshape", [t, s.name], [t + "_r"], name=t + "_reshape"))
        new_nodes.append(helper.make_node("Concat", [a + "_r", b + "_r"], [tag + "_w" + ph], name=tag + "_catw" + ph, axis=3))
        s2 = numpy_helper.from_array(np.array([N, C, H, 2 * Wd], np.int64), tag + "_rs_w" + ph)
        new_inits.append(s2)
        new_nodes.append(helper.make_node("Reshape", [tag + "_w" + ph, s2.name], [tag + "_e" + ph], name=tag + "_wreshape" + ph))

    # interleave H: [N,C,H,2W] -> [N*C,H,1,2W] concat axis 2 -> [N*C,H,2,2W] -> [N,C,2H,2W]
    for ph in ("0", "1"):
        t = tag + "_e" + ph
        s = numpy_helper.from_array(np.array([N * C, H, 1, 2 * Wd], np.int64), tag + "_rh" + ph)
        new_inits.append(s)
        new_nodes.append(helper.make_node("Reshape", [t, s.name], [t + "_r"], name=t + "_reshapeh"))
    new_nodes.append(helper.make_node("Concat", [tag + "_e0_r", tag + "_e1_r"], [tag + "_h"], name=tag + "_cath", axis=2))
    s3 = numpy_helper.from_array(np.array([N, C, 2 * H, 2 * Wd], np.int64), tag + "_rs_out")
    new_inits.append(s3)
    new_nodes.append(helper.make_node("Reshape", [tag + "_h", s3.name], [n.output[0]], name=tag + "_outreshape"))

g = helper.make_graph(new_nodes, m.graph.name, list(m.graph.input), list(m.graph.output),
                      initializer=[i for i in m.graph.initializer] + new_inits)
mm = helper.make_model(g, opset_imports=list(m.opset_import))
onnx.save(mm, dst)
print("replaced", count, "ConvTranspose nodes; nodes now", len(new_nodes))
