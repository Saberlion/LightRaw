"""Report ESAM3 stage5 convolution FLOPs and large scalar-subtract nodes.

usage: analyze_stage5_ops.py <stage5.onnx>
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

m = shape_inference.infer_shapes(onnx.load(sys.argv[1]), check_type=False, strict_mode=False)
g = m.graph
values = list(g.value_info) + list(g.input) + list(g.output)
shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim] for v in values}
inits = {i.name: i for i in g.initializer}
for i in g.initializer:
    shapes.setdefault(i.name, list(i.dims))
types = {v.name: v.type.tensor_type.elem_type for v in values}
print("InstanceNormalization inputs:")
for n in g.node:
    if n.op_type == "InstanceNormalization":
        print(n.name, shapes.get(n.input[0]), "elem_type", types.get(n.input[0]))
print("Convolutions:")
for n in g.node:
    if n.op_type != "Conv" or n.input[1] not in inits:
        continue
    w = numpy_helper.to_array(inits[n.input[1]])
    out = shapes.get(n.output[0])
    if not out or any(not isinstance(d, int) for d in out):
        continue
    flops = 2 * int(np.prod(out)) * int(np.prod(w.shape[1:]))
    print(f"{flops / 1e9:8.3f} GF  {n.name}\n  input={shapes.get(n.input[0])} weight={list(w.shape)} output={out}")
print("Large Sub nodes (>=1M elements):")
rows = []
for n in g.node:
    if n.op_type != "Sub":
        continue
    out = shapes.get(n.output[0])
    if not out or any(not isinstance(d, int) for d in out):
        continue
    count = int(np.prod(out))
    if count >= 1_000_000:
        rows.append((count, n, out))
for count, n, out in sorted(rows, reverse=True, key=lambda r: r[0]):
    print(f"{count / 1e6:8.2f} M  {n.name} output={out} inputs={[shapes.get(i) for i in n.input]}")
