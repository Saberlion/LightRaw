"""Ablation for timing: replace every node of the given op types by Identity (keep the
first input and the output name), so the compiled model's time change shows the cost
share of those operators. Results are NOT numerically valid.
usage: ablate_ops.py <src.onnx> <dst.onnx> <OpType>[,<OpType>...]
"""
import sys

import onnx

src, dst, ops = sys.argv[1], sys.argv[2], set(sys.argv[3].split(","))
model = onnx.load(src)
graph = model.graph
count = 0
nodes = []
for n in graph.node:
    if n.op_type in ops and n.input:
        nodes.append(onnx.helper.make_node("Identity", [n.input[0]], list(n.output), name=n.name))
        count += 1
    else:
        nodes.append(n)
del graph.node[:]
graph.node.extend(nodes)
# outputs produced by an ablated node may now carry a different shape; drop stale value_info
del graph.value_info[:]
onnx.save(model, dst)
print(f"ablated {count} nodes of {sorted(ops)}")
