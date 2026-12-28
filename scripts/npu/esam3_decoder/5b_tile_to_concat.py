"""Replace large single-axis Tiles by a Concat of copies (exact data movement).

usage: tile_to_concat.py <in.onnx> <out.onnx> [min_elems] [max_reps]
A Tile whose repeats are 1 on every axis except one, whose output has at least
`min_elems` elements and at most `max_reps` copies, becomes
Concat([x] * reps, axis).  The runtime's tile kernel is slow for such repeats
while a Concat of copies takes a few ms (measured 2026-12-29: [1, 200, 72, 8]
-> [1, 200, 5184, 8]: 184-210 ms vs 2-4 ms on X90 / XE90).
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
min_elems = int(sys.argv[3]) if len(sys.argv) > 3 else 1_000_000
max_reps = int(sys.argv[4]) if len(sys.argv) > 4 else 1024

m = shape_inference.infer_shapes(onnx.load(src), check_type=False, strict_mode=False)
g = m.graph
inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in g.value_info}
nodes = []
converted = 0
for n in g.node:
    if n.op_type == "Tile" and n.input[1] in inits:
        reps = inits[n.input[1]].reshape(-1).tolist()
        out = shapes.get(n.output[0])
        if out and sum(1 for r in reps if r != 1) == 1 and all(isinstance(d, int) for d in out):
            elems = int(np.prod(out))
            axis = reps.index(max(reps))
            if elems >= min_elems and reps[axis] <= max_reps:
                nodes.append(onnx.helper.make_node("Concat", [n.input[0]] * reps[axis], list(n.output), axis=axis, name=n.name + "_concat"))
                converted += 1
                continue
    nodes.append(n)
del g.node[:]
g.node.extend(nodes)
onnx.save(m, dst)
print("converted", converted, "of", sum(1 for n in nodes if n.op_type in ("Tile", "Concat") and n.name.endswith("_concat")) + sum(1 for n in nodes if n.op_type == "Tile"), "tiles")
