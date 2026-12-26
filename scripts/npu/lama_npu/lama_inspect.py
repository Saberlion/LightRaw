"""Inspect the LaMa export: dangling Shape inputs, dynamic tensors, fp16 casts.
usage: lama_inspect.py <model.onnx>"""
import collections
import sys

import onnx

m = onnx.load(sys.argv[1])
g = m.graph
produced = {o for n in g.node for o in n.output} | {i.name for i in g.initializer} | {i.name for i in g.input}
cons = collections.defaultdict(list)
for n in g.node:
    for i in n.input:
        cons[i].append(n)
print("opset:", [(o.domain, o.version) for o in m.opset_import], "inputs:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.input])
print("outputs:", [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in g.output])
dangling = [(n.name, n.op_type, [i for i in n.input if i not in produced]) for n in g.node if any(i not in produced for i in n.input if i)]
print("nodes with dangling inputs:", len(dangling))
for d in dangling[:6]:
    print("  ", d)
shapes = [n for n in g.node if n.op_type == "Shape"]
print("Shape nodes:", len(shapes), "consumers of Shape outputs:", collections.Counter(c.op_type for n in shapes for c in cons[n.output[0]]))
print("Cast nodes:", sum(1 for n in g.node if n.op_type == "Cast"), "to types:", collections.Counter(a.i for n in g.node if n.op_type == "Cast" for a in n.attribute if a.name == "to"))
print("initializers dtypes:", collections.Counter(i.data_type for i in g.initializer))
