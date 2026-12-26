"""Dump a named subgraph of a model with shapes, constants and attributes.
usage: dump_nodes.py <model.onnx> <name-prefix> [max-nodes]"""
import collections
import sys

import onnx
from onnx import numpy_helper, shape_inference

m = onnx.shape_inference.infer_shapes(onnx.load(sys.argv[1]), check_type=False, strict_mode=False)
prefix = sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 80
sh = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
      for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
const = {n.output[0]: numpy_helper.to_array(next(a.t for a in n.attribute if a.name == "value"))
         for n in m.graph.node if n.op_type == "Constant"}
def np_round(flat):
    return [round(float(v), 4) for v in flat]


shown = 0
for idx, n in enumerate(m.graph.node):
    if prefix.startswith('@'):
        lo, count = (int(v) for v in prefix[1:].split(':'))
        if not (lo <= idx < lo + count):
            continue
    elif not n.name.startswith(prefix):
        continue
    if n.op_type == "Constant":
        continue
    ins = []
    for i in n.input:
        arr = init.get(i, const.get(i))
        if arr is not None:
            flat = arr.reshape(-1)
            ins.append("%s[%s]%s" % (i[-28:], "x".join(str(d) for d in arr.shape),
                                     ("=" + str(np_round(flat)) if flat.size <= 4 else "")))
        else:
            ins.append("%s%s" % (i[-30:], sh.get(i, "")))
    attrs = {a.name: (list(a.ints) if a.type == 7 else (a.f if a.type == 1 else a.i)) for a in n.attribute}
    print("%4d %-13s %-10s <- %s -> %s %s" % (idx, n.name[len(prefix):][-22:], n.op_type, " | ".join(ins),
                                             [sh.get(o) for o in n.output][:1], attrs if attrs else ""))
    shown += 1
    if shown >= limit:
        break

