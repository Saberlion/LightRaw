"""Dump the nodes of one LaMa FFC branch with shapes and constant inputs.
usage: ffc_branch.py <model.onnx> [branch-substring] [max-nodes]"""
import collections
import sys

import onnx
from onnx import numpy_helper, shape_inference

m = onnx.shape_inference.infer_shapes(onnx.load(sys.argv[1]), check_type=False, strict_mode=False)
key = sys.argv[2] if len(sys.argv) > 2 else ""
lo = int(sys.argv[4]) if len(sys.argv) > 4 else 0
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 90
sh = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
      for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
cons = collections.defaultdict(list)
for n in m.graph.node:
    for i in n.input:
        cons[i].append(n)
shown = 0
for idx, n in enumerate(m.graph.node):
    if idx < lo or (key and key not in n.name):
        continue
    ins = []
    for i in n.input:
        if i in init:
            a = init[i]
            ins.append("%s[%s]%s" % (i[-22:], "x".join(str(d) for d in a.shape), ("=" + str(a.reshape(-1)[:3].tolist())) if a.size <= 8 else ""))
        else:
            ins.append("%s%s" % (i[-34:], sh.get(i, "")))
    attrs = {a.name: (list(a.ints) if a.type == 7 else (a.f if a.type == 1 else a.i)) for a in n.attribute}
    print("%4d %-28s %-11s <- %s -> %s %s" % (idx, n.name[-28:], n.op_type, " | ".join(ins), [sh.get(o, "?") for o in n.output][:1], attrs if attrs else ""))
    shown += 1
    if shown >= limit:
        break
