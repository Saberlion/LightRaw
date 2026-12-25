"""Re-shape the stock 1024x1024 BiRefNet export to a smaller square input.

The decoder splits the 1024-wide feature maps with constant `split` lists
along the last two axes (66 Split nodes); at another input size every entry
has to be scaled by the same factor. onnxsim then re-infers the whole graph.

usage: birefnet_reshape.py <model.onnx> <out.onnx> <size>
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

sys.setrecursionlimit(200000)
import onnxsim  # noqa: E402

src, dst, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
OLD = 1024
factor = size / OLD
m = onnx.load(src)
inits = {i.name: i for i in m.graph.initializer}
by_out = {o: n for n in m.graph.node for o in n.output}
scaled = 0
for n in m.graph.node:
    if n.op_type != "Split":
        continue
    axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
    if axis not in (-1, -2):
        continue
    attr = next((a for a in n.attribute if a.name == "split"), None)
    arr = None
    if attr is not None:
        values = [int(v) for v in attr.ints]
    elif len(n.input) > 1:
        if n.input[1] in inits:
            arr = numpy_helper.to_array(inits[n.input[1]])
        else:
            producer = by_out.get(n.input[1])
            arr = None
            if producer is not None and producer.op_type == "Constant":
                arr = numpy_helper.to_array(next(a.t for a in producer.attribute if a.name == "value"))
        if arr is None:
            continue
        values = [int(v) for v in arr.reshape(-1)]
    else:
        continue
    if sum(values) != OLD:
        continue
    new_values = [int(round(v * factor)) for v in values]
    if attr is not None:
        attr.ints[:] = new_values
    else:
        name = n.input[1] + "_split_%d" % size
        m.graph.initializer.append(numpy_helper.from_array(np.array(new_values, arr.dtype), name))
        n.input[1] = name
    scaled += 1
print("scaled Split nodes:", scaled)
m = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sim, ok = onnxsim.simplify(m, overwrite_input_shapes={m.graph.input[0].name: [1, 3, size, size]})
print("simplify ok=", ok, "nodes", len(m.graph.node), "->", len(sim.graph.node))
onnx.save(sim, dst)
