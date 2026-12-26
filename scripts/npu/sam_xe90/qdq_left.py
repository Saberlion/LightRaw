"""List remaining QuantizeLinear/DequantizeLinear nodes with their producers
and consumers. usage: qdq_left.py <model.onnx>"""
import collections
import sys

import onnx
from onnx import numpy_helper

m = onnx.load(sys.argv[1])
nodes = list(m.graph.node)
inits = {i.name: i for i in m.graph.initializer}
by_out = {o: n for n in nodes for o in n.output}
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        cons[i].append(n)
left = [n for n in nodes if "equantizeLinear" in n.op_type]
print("nodes:", len(left), collections.Counter(n.op_type for n in left))
for n in left[:6]:
    print("--- %s [%s] -> %s" % (n.name[-70:], n.op_type, [o[-50:] for o in n.output]))
    for i in n.input:
        p = by_out.get(i)
        kind = ("init %s %s" % (list(inits[i].dims), inits[i].data_type)) if i in inits else ("node " + p.op_type if p else "graph input/none")
    for i in n.input:
        p = by_out.get(i)
        kind = ("init %s dtype %s" % (list(inits[i].dims), inits[i].data_type)) if i in inits else ("node [" + p.op_type + "]" if p else "none")
        print("    <- %-60s %s" % (i[-60:], kind))
    for c in cons[n.output[0]]:
        print("    -> [%s] %s" % (c.op_type, c.name[-60:]))
