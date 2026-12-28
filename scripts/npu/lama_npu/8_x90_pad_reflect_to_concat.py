"""X90: Pad (mode=reflect, 1 px on H/W) is pathologically slow on the X90 NPU
(measured: [1,384,96,96] -> 98x98 104.7 ms, [1,192,...] 45.8 ms, [1,128,...]
34.0 ms; Relu/Add on the same tensors are 2-4 ms). The LaMa graph has 75 such
Pads, ~2.5-3 s of the 8.4 s X90 run.

Replace each with the equivalent contiguous Slice + Concat construction:
  top = x[:, :, 1:2, :], bottom = x[:, :, -2:-1, :] -> concat rows
  left = xh[:, :, :, 1:2], right = xh[:, :, :, -2:-1] -> concat cols
(reflect padding by 1 duplicates the adjacent row/column.)

The same kernel is even slower on the graph inputs: the two 3 px reflect pads
([1,4,768,768] -> 774^2 and [1,64,768,768]) cost 670 ms and 38 ms of the 2.3 s
run (2026-12-29 per-kernel profile).  A pad of p pixels is built from p one-row
(or one-column) slices per side, in reflect order:
  top rows    x[p], x[p-1], ..., x[1]
  bottom rows x[H-2], x[H-3], ..., x[H-1-p]
so every Pad with symmetric H/W padding becomes Slice + Concat.

usage: 8_x90_pad_reflect_to_concat.py <in.onnx> <out.onnx>"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
inits = {i.name: i for i in m.graph.initializer}

new_nodes, new_inits = [], []


def const(name, arr):
    return numpy_helper.from_array(np.array(arr, np.int64), name)


for nm, val in (("x90pad_axh", [2]), ("x90pad_axw", [3])):
    new_inits.append(const(nm, val))

padcount = 0
for n in m.graph.node:
    if n.op_type != "Pad":
        new_nodes.append(n)
        continue
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    mode = a.get("mode", b"constant")
    pads = a.get("pads")
    if pads is None and len(n.input) > 1 and n.input[1] in inits:
        pads = [int(v) for v in numpy_helper.to_array(inits[n.input[1]]).reshape(-1)]
    pads = list(pads) if pads is not None else None
    symmetric = (pads is not None and len(pads) == 8 and pads[0] == pads[1] == pads[4] == pads[5] == 0
                 and 0 < pads[2] == pads[6] and 0 < pads[3] == pads[7])
    if str(mode).lower() not in ("b'reflect'", "reflect") or not symmetric:
        new_nodes.append(n)
        continue
    padcount += 1
    tag = "x90pad_%d" % padcount
    x, y = n.input[0], n.output[0]
    # rows: top slices x[p], x[p-1], .. x[1]; bottom slices x[H-2], x[H-3], ..
    parts = []
    ph = pads[2]
    for k in range(ph):
        s, e = "x90pad_s_%d_%d" % (ph, k), "x90pad_e_%d_%d" % (ph, k)
        if s not in inits and not any(i.name == s for i in new_inits):
            new_inits.extend([const(s, [ph - k]), const(e, [ph - k + 1])])
        out = tag + "_t%d" % k
        new_nodes.append(helper.make_node("Slice", [x, s, e, "x90pad_axh"], [out], name=out))
        parts.append(out)
    parts.append(x)
    for k in range(ph):
        s, e = "x90pad_bs_%d_%d" % (ph, k), "x90pad_be_%d_%d" % (ph, k)
        if not any(i.name == s for i in new_inits):
            new_inits.extend([const(s, [-(k + 2)]), const(e, [-(k + 1)])])
        out = tag + "_b%d" % k
        new_nodes.append(helper.make_node("Slice", [x, s, e, "x90pad_axh"], [out], name=out))
        parts.append(out)
    xh = tag + "_xh"
    new_nodes.append(helper.make_node("Concat", parts, [xh], name=xh, axis=2))
    # cols: left slices xh[:, :, :, p], ..; right slices xh[:, :, :, W-2], ..
    parts = []
    pw = pads[3]
    for k in range(pw):
        s, e = "x90pad_s_%d_%d" % (pw, k), "x90pad_e_%d_%d" % (pw, k)
        if not any(i.name == s for i in new_inits):
            new_inits.extend([const(s, [pw - k]), const(e, [pw - k + 1])])
        out = tag + "_l%d" % k
        new_nodes.append(helper.make_node("Slice", [xh, s, e, "x90pad_axw"], [out], name=out))
        parts.append(out)
    parts.append(xh)
    for k in range(pw):
        s, e = "x90pad_bs_%d_%d" % (pw, k), "x90pad_be_%d_%d" % (pw, k)
        if not any(i.name == s for i in new_inits):
            new_inits.extend([const(s, [-(k + 2)]), const(e, [-(k + 1)])])
        out = tag + "_r%d" % k
        new_nodes.append(helper.make_node("Slice", [xh, s, e, "x90pad_axw"], [out], name=out))
        parts.append(out)
    new_nodes.append(helper.make_node("Concat", parts, [y], name=tag + "_out", axis=3))

m.graph.ClearField("node")
m.graph.node.extend(new_nodes)
m.graph.initializer.extend(new_inits)
onnx.save(m, dst)
print("replaced", padcount, "reflect pads with slice+concat; nodes now", len(new_nodes))
