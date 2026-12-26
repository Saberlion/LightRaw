"""X90: the four stride-2 3x3 encoder convs (Conv_9588/9590/9592/9594) use an
explicit pre-Pad node and pads=[0,0,0,0]; on the X90 that combination is
pathologically slow (Conv_9588 ~668 ms vs 6 ms on XE90, measured via encoder
prefix truncations). Re-express them as pads=[1,1,1,1] directly on the
pre-Pad tensor (mathematically identical) to see whether a different kernel
is selected.

usage: 5_x90_stride2_pads.py <in.onnx> <out.onnx>"""
import sys

import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
by = {n.name: n for n in m.graph.node}
prod = {o: n for n in m.graph.node for o in n.output}
inits = {i.name: i for i in m.graph.initializer}
changed = 0
for n in m.graph.node:
    if n.op_type != "Conv":
        continue
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    if a.get("strides") != [2, 2] or a.get("pads") != [0, 0, 0, 0]:
        continue
    padnode = prod.get(n.input[0])
    if padnode is None or padnode.op_type != "Pad":
        continue
    pa = {x.name: helper.get_attribute_value(x) for x in padnode.attribute}
    pads = list(pa.get("pads", []))
    if not pads and len(padnode.input) > 1 and padnode.input[1] in inits:
        pads = [int(v) for v in numpy_helper.to_array(inits[padnode.input[1]]).reshape(-1)]
    if pads != [0, 0, 1, 1, 0, 0, 1, 1]:
        print("skip", n.name, "pad attrs", pads)
        continue
    new_in = padnode.input[0]
    for x in n.attribute:
        if x.name == "pads":
            del x.ints[:]
            x.ints.extend([1, 1, 1, 1])
    n.input[0] = new_in
    changed += 1
    print("rewired", n.name, "from", padnode.name, "pads->[1,1,1,1]")
onnx.save(m, dst)
print("changed", changed)
