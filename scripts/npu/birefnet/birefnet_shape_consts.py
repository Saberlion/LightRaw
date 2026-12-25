"""Distinct small integer constants (shape-like) in the BiRefNet export.
usage: birefnet_shape_consts.py <model.onnx>"""
import collections
import sys

import onnx
from onnx import numpy_helper

m = onnx.load(sys.argv[1])
inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
consts = {n.output[0]: numpy_helper.to_array(a.t) for n in m.graph.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"}
cnt = collections.Counter()
ops = collections.defaultdict(set)
for n in m.graph.node:
    for k, name in enumerate(n.input):
        arr = inits.get(name, consts.get(name))
        if arr is None or arr.dtype.kind not in "iu" or arr.size == 0 or arr.size > 8:
            continue
        key = (n.op_type, tuple(int(v) for v in arr.reshape(-1)))
        cnt[key] += 1
        ops[n.op_type].add(key[1])
for op in sorted(ops):
    print(op, len(ops[op]), "distinct:", sorted(ops[op], key=lambda t: (len(t), t))[:40])
