"""List the Cast nodes of a model with the kind of their input.
usage: cast_inspect.py <model.onnx>"""
import collections
import sys

import onnx

m = onnx.load(sys.argv[1])
inits = {i.name: i.data_type for i in m.graph.initializer}
by_out = {o: n for n in m.graph.node for o in n.output}
cons = collections.defaultdict(list)
for n in m.graph.node:
    for i in n.input:
        cons[i].append(n)
rows = collections.Counter()
examples = {}
for n in m.graph.node:
    if n.op_type != "Cast":
        continue
    to = next(a.i for a in n.attribute if a.name == "to")
    src = n.input[0]
    kind = "init(fp%s)" % {1: "32", 10: "16", 7: "int64"}.get(inits[src], inits[src]) if src in inits else "node:" + by_out[src].op_type if src in by_out else "graph input"
    users = ",".join(sorted({c.op_type for c in cons[n.output[0]]}))
    rows[(to, kind, users)] += 1
    examples.setdefault((to, kind, users), n.name)
for key, count in rows.most_common():
    print(count, "to=%d" % key[0], key[1], "-> used by", key[2], "e.g.", examples[key][-40:])
