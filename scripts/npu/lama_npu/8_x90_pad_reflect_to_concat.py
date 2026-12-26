"""X90: Pad (mode=reflect, 1 px on H/W) is pathologically slow on the X90 NPU
(measured: [1,384,96,96] -> 98x98 104.7 ms, [1,192,...] 45.8 ms, [1,128,...]
34.0 ms; Relu/Add on the same tensors are 2-4 ms). The LaMa graph has 75 such
Pads, ~2.5-3 s of the 8.4 s X90 run.

Replace each with the equivalent contiguous Slice + Concat construction:
  top = x[:, :, 1:2, :], bottom = x[:, :, -2:-1, :] -> concat rows
  left = xh[:, :, :, 1:2], right = xh[:, :, :, -2:-1] -> concat cols
(reflect padding by 1 duplicates the adjacent row/column.)

usage: 8_x90_pad_reflect_to_concat.py <in.onnx> <out.onnx>"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
inits = {i.name: i for i in m.graph.initializer}


def const(name, arr):
    return numpy_helper.from_array(np.array(arr, np.int64), name)


new_nodes, new_inits = [], []
# shared slice constants
for nm, val in (("x90pad_s1", [1]), ("x90pad_e2", [2]), ("x90pad_sm2", [-2]), ("x90pad_em1", [-1]),
                ("x90pad_axh", [2]), ("x90pad_axw", [3])):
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
    if str(mode).lower() not in ("b'reflect'", "reflect") or pads != [0, 0, 1, 1, 0, 0, 1, 1]:
        new_nodes.append(n)
        continue
    padcount += 1
    tag = "x90pad_%d" % padcount
    x, y = n.input[0], n.output[0]
    # rows: top, x, bottom
    new_nodes.append(helper.make_node("Slice", [x, "x90pad_s1", "x90pad_e2", "x90pad_axh"], [tag + "_top"], name=tag + "_top"))
    new_nodes.append(helper.make_node("Slice", [x, "x90pad_sm2", "x90pad_em1", "x90pad_axh"], [tag + "_bot"], name=tag + "_bot"))
    new_nodes.append(helper.make_node("Concat", [tag + "_top", x, tag + "_bot"], [tag + "_xh"], name=tag + "_xh", axis=2))
    # cols: left, xh, right
    new_nodes.append(helper.make_node("Slice", [tag + "_xh", "x90pad_s1", "x90pad_e2", "x90pad_axw"], [tag + "_left"], name=tag + "_left"))
    new_nodes.append(helper.make_node("Slice", [tag + "_xh", "x90pad_sm2", "x90pad_em1", "x90pad_axw"], [tag + "_right"], name=tag + "_right"))
    new_nodes.append(helper.make_node("Concat", [tag + "_left", tag + "_xh", tag + "_right"], [y], name=tag + "_out", axis=3))

m.graph.ClearField("node")
m.graph.node.extend(new_nodes)
m.graph.initializer.extend(new_inits)
onnx.save(m, dst)
print("replaced", padcount, "reflect pads with slice+concat; nodes now", len(new_nodes))
