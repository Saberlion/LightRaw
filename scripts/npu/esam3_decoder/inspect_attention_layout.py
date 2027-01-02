"""Print ESAM3 attention MatMul shapes and their short producer chains.

usage: inspect_attention_layout.py <stage.onnx> [--limit 24]
Diagnostic only; helps map compiler-inserted layout kernels back to ONNX nodes.
"""
import argparse
from collections import Counter

import onnx
from onnx import shape_inference

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--limit", type=int, default=24)
p.add_argument("--contains", default="", help="only print MatMul node names containing this text")
p.add_argument("--names-only", action="store_true")
p.add_argument("--min-rank", type=int, default=4)
a = p.parse_args()
m = onnx.load(a.model)
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
values = list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)
shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim] for v in values}
for init in m.graph.initializer:
    shapes.setdefault(init.name, list(init.dims))
producers = {o: n for n in m.graph.node for o in n.output}
counts = Counter()


def brief(tensor):
    node = producers.get(tensor)
    if node is None:
        return f"INPUT {tensor} {shapes.get(tensor)}"
    return f"{node.op_type} {node.name} {shapes.get(node.output[0])}"


for node_index, node in enumerate(m.graph.node):
    if node.op_type != "MatMul":
        continue
    shape = tuple(shapes.get(node.output[0]) or ())
    counts[shape] += 1
    if node.name.endswith("padv_mm") or len(shape) < a.min_rank or a.contains not in node.name:
        continue
    if a.limit <= 0:
        continue
    a.limit -= 1
    if a.names_only:
        print(node_index, repr(node.name), shapes.get(node.input[0]), shapes.get(node.input[1]), "->", shapes.get(node.output[0]))
        continue
    print(f"\nMATMUL {node.name}\n  A {shapes.get(node.input[0])}\n  B {shapes.get(node.input[1])}\n  Y {shapes.get(node.output[0])}")
    for side, tensor in zip(("A", "B"), node.input[:2]):
        print(f"  {side} chain:")
        current = tensor
        seen = set()
        for _ in range(6):
            print("    " + brief(current))
            parent = producers.get(current)
            if parent is None or current in seen or not parent.input:
                break
            seen.add(current)
            current = parent.input[0]
print("\nRank>=4 MatMul output shape counts:")
for shape, count in counts.most_common():
    if len(shape) >= 4:
        print(count, shape)
