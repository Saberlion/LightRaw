"""Write a probe node list for the LaMa model: a spread of nodes through the graph.
usage: pick_nodes.py <model.onnx> <out-file> [idx,idx,...]"""
import sys

import onnx

m = onnx.load(sys.argv[1])
nodes = list(m.graph.node)
if len(sys.argv) > 3:
    idx = [int(v) for v in sys.argv[3].split(",")]
else:
    idx = [5, 10, 17, 31, 60, 100, 200, 400, 700, 1000, 1200, 1300, 1400, 1450, 1500, 1525]
picks = [nodes[i] for i in idx]
open(sys.argv[2], "w").write(";".join(n.name + ":0" for n in picks))
print(len(picks), [n.name for n in picks][:6], "...")
