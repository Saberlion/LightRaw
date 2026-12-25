"""Count shape constants that pin the 1024x1024 input of the BiRefNet export.
usage: birefnet_pins.py <model.onnx> <size>"""
import collections
import sys

import numpy as np
import onnx
from onnx import numpy_helper

m = onnx.load(sys.argv[1])
size = int(sys.argv[2])
f = size / 1024
inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
consts = {n.output[0]: numpy_helper.to_array(a.t) for n in m.graph.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"}
by_out = {o: n for n in m.graph.node for o in n.output}


def const(name):
    return inits.get(name, consts.get(name))


pins = collections.Counter()
examples = {}
for n in m.graph.node:
    for k, name in enumerate(n.input):
        arr = const(name)
        if arr is None or arr.dtype.kind not in "iu" or arr.size == 0 or arr.size > 64:
            continue
        vals = [int(v) for v in arr.reshape(-1)]
        # token counts / window grids of the 1024 export: 65536 (256^2), 4096 (64^2), 256, 128, 64, 1024
        hit = [v for v in vals if v in (65536, 4096, 16384, 1024)]
        if hit and n.op_type in ("Reshape", "Slice", "Transpose", "Split", "Tile", "Expand", "Concat", "Mul", "Add", "Div", "Range", "GatherElements", "GridSample", "Unsqueeze", "Squeeze"):
            pins[n.op_type] += 1
            examples.setdefault(n.op_type, []).append((n.name[-44:], k, vals[:8]))
print("int constants (<=64 elems) with 1024-export spatial sizes, by consumer op:")
for op, c in pins.most_common():
    print("  %-14s %4d   e.g. %s" % (op, c, examples[op][:2]))
print("total:", sum(pins.values()))
