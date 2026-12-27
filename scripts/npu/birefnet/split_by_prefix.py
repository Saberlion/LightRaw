"""Split an ONNX model into two models by node-name prefix, for timing them separately.

usage: split_by_prefix.py <src.onnx> <outA.onnx> <outB.onnx> <prefixA>
Model A keeps the nodes whose name starts with <prefixA>; model B keeps the rest.
With "!<p1>,<p2>,..." the selection is inverted: A keeps the nodes whose name starts
with none of the listed prefixes.
Tensors flowing from A to B become outputs of A and inputs of B (and vice versa is
not supported: A must precede B). Graph inputs/outputs and initializers are copied
as needed, and shapes come from ONNX shape inference.
"""
import sys
from collections import Counter

import onnx
from onnx import helper

src, out_a, out_b, prefix_a = sys.argv[1:5]
model = onnx.load(src)
graph = model.graph
inferred = onnx.shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
vi = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
init_names = {t.name for t in graph.initializer}
graph_inputs = [i.name for i in graph.input]
graph_outputs = [o.name for o in graph.output]

if prefix_a.startswith("!"):
    skip = tuple(prefix_a[1:].split(","))

    def in_a(name):
        return not name.startswith(skip)
else:
    def in_a(name):
        return name.startswith(prefix_a)

nodes_a = [n for n in graph.node if in_a(n.name)]
nodes_b = [n for n in graph.node if not in_a(n.name)]
produced_a = {o for n in nodes_a for o in n.output}
produced_b = {o for n in nodes_b for o in n.output}
used_b = {i for n in nodes_b for i in n.input if i}
used_a = {i for n in nodes_a for i in n.input if i}
a_to_b = sorted(produced_a & used_b)
b_to_a = sorted(produced_b & used_a)
if b_to_a:
    raise SystemExit(f"model B feeds model A ({len(b_to_a)} tensors); split point is not a cut")


def value_info(name):
    v = vi.get(name)
    if v is None:
        raise SystemExit(f"no shape for boundary tensor {name}")
    return helper.make_tensor_value_info(name, v.type.tensor_type.elem_type,
                                         [d.dim_value for d in v.type.tensor_type.shape.dim])


def build(nodes, inputs, outputs, name):
    used = {i for n in nodes for i in n.input if i in init_names}
    inits = [t for t in graph.initializer if t.name in used]
    g = helper.make_graph(nodes, name, [value_info(i) for i in inputs], [value_info(o) for o in outputs], initializer=inits)
    m = helper.make_model(g, opset_imports=list(model.opset_import), producer_name="lightraw-split-by-prefix")
    m.ir_version = model.ir_version
    return m


inputs_a = [i for i in graph_inputs if i in used_a]
outputs_a = [o for o in a_to_b] + [o for o in graph_outputs if o in produced_a]
inputs_b = a_to_b + [i for i in graph_inputs if i in used_b]
outputs_b = [o for o in graph_outputs]
onnx.save(build(nodes_a, inputs_a, outputs_a, "A"), out_a)
onnx.save(build(nodes_b, inputs_b, outputs_b, "B"), out_b)
print(f"A: {len(nodes_a)} nodes, {len(inputs_a)} in, {len(outputs_a)} out; ops {dict(Counter(n.op_type for n in nodes_a))}")
print(f"B: {len(nodes_b)} nodes, {len(inputs_b)} in ({len(a_to_b)} from A), {len(outputs_b)} out; ops {dict(Counter(n.op_type for n in nodes_b))}")
