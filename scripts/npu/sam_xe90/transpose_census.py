"""Group the Transpose nodes of a model by (input rank, perm) with counts.
usage: transpose_census.py <model.onnx>"""
import collections
import sys

import onnx
from onnx import shape_inference

m = onnx.shape_inference.infer_shapes(onnx.load(sys.argv[1]), check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
          for v in list(m.graph.value_info) + list(m.graph.input)}
by_out = {o: n for n in m.graph.node for o in n.output}
census = collections.Counter()
example = {}
for n in m.graph.node:
    if n.op_type != "Transpose":
        continue
    perm = list(next(a for a in n.attribute if a.name == "perm").ints)
    shape = shapes.get(n.input[0], ["?"])
    producer = by_out.get(n.input[0])
    key = (len(shape), tuple(perm))
    census[key] += 1
    example.setdefault(key, (n.name[-44:], shape))
for key, count in census.most_common():
    rank, perm = key
    name, shape = example[key]
    print("%4d  rank %d perm %s  e.g. %s %s" % (count, rank, list(perm), name, shape))
