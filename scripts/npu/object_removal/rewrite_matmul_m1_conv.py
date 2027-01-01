"""Reshape M=1 2D MatMul ([1,K]x[K,N], the Gemm-rewritten embedding linears) to 3D
batch-1 ([1,1,K]x[1,K,N]) which the Mate 80 NPUCL cube supports (M=1 2D is rejected).
usage: rewrite_unet_emb.py <in.onnx> <out.onnx> [check]
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
do_check = len(sys.argv) > 3
m = onnx.load(src)
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
      for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
for i in m.graph.initializer:
    sh.setdefault(i.name, list(i.dims))
g = m.graph
inits = {i.name: i for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
cons = {}
for n in g.node:
    for i in n.input:
        cons.setdefault(i, []).append(n)

def const(name, arr):
    g.initializer.append(numpy_helper.from_array(np.asarray(arr, np.int64), name))
    return name

new_nodes = []
cnt = 0
for n in g.node:
    if n.op_type == "MatMul":
        a, b = n.input[0], n.input[1]
        sa, sb = sh.get(a), sh.get(b)
        if sa and sb and len(sa) == 2 and len(sb) == 2 and sa[0] == 1 and b in inits:
            K, N = sa[1], sb[1]
            p = f"emb{cnt}_"
            # Mate 80 cube rejects M=1 MatMul (and Tile/Expand padding hit NZ format).
            # Vector-matrix product as Conv1x1: [1,K,1,1] * [N,K,1,1] -> [1,N,1,1].
            w = numpy_helper.to_array(inits[b]).astype(np.float32)  # [K,N]
            w4 = np.ascontiguousarray(w.T.reshape(N, K, 1, 1))
            w4name = p+"w4"
            g.initializer.append(numpy_helper.from_array(w4, w4name))
            a4 = p+"a4"; o4 = p+"o4"
            new_nodes.append(helper.make_node("Reshape", [a, const(p+"sa4", [1, K, 1, 1])], [a4]))
            new_nodes.append(helper.make_node("Conv", [a4, w4name], [o4], kernel_shape=[1, 1]))
            new_nodes.append(helper.make_node("Reshape", [o4, const(p+"so", [1, N])], [n.output[0]]))
            cnt += 1
            continue
    new_nodes.append(n)
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
onnx.save(m, dst)
print(f"reshaped {cnt} M=1 MatMul to 3D batch-1; nodes now {len(g.node)}")
