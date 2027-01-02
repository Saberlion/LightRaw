"""Inspect the ancestry and boundary of one SAM global-attention query chunk.

usage: inspect_chunk.py <sam_chunk.onnx> [--block 2] [--chunk 0]
The block input is the norm1 input; ancestry stops there. This exposes the same
LN+qkv+attention region used by the 29-segment chain.
"""
import argparse
from collections import Counter

import onnx
from onnx import shape_inference

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--block", type=int, default=2)
p.add_argument("--chunk", type=int, default=0)
a = p.parse_args()
m = shape_inference.infer_shapes(onnx.load(a.model), check_type=False, strict_mode=False)
g = m.graph
nodes = list(g.node)
producers = {o: n for n in nodes for o in n.output}
shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
          for v in list(g.value_info) + list(g.input) + list(g.output)}
for init in g.initializer:
    shapes.setdefault(init.name, list(init.dims))
inits = {i.name for i in g.initializer}
prefix = f"/image_encoder/blocks.{a.block}/attn/"
concat = producers.get(prefix + "chunk_concat_output_0") or next(n for n in nodes if n.name == prefix + "chunk_concat")
out = concat.input[a.chunk]
norm = next(n for n in nodes if n.name == f"/image_encoder/blocks.{a.block}/norm1/LayerNormalization")
block_input = norm.input[0]
selected = set()
stack = [out]
while stack:
    tensor = stack.pop()
    if tensor == block_input:
        continue
    node = producers.get(tensor)
    if node is None or node.name in selected:
        continue
    selected.add(node.name)
    stack.extend(node.input)
ordered = [n for n in nodes if n.name in selected]
print(f"block={a.block} chunk={a.chunk} nodes={len(ordered)} output={out} {shapes.get(out)} block_input={block_input}")
print("ops:", dict(Counter(n.op_type for n in ordered)))
print("boundary inputs:")
selected_outputs = {o for n in ordered for o in n.output}
for n in ordered:
    for i in n.input:
        if i and i not in inits and i not in selected_outputs:
            print(" ", i, shapes.get(i))
print("nodes:")
for n in ordered:
    print(f"{nodes.index(n):4d} {n.op_type:20s} {n.name}  {[shapes.get(i) for i in n.input[:2]]} -> {shapes.get(n.output[0])}")
