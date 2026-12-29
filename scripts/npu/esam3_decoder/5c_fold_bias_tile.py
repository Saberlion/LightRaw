"""Replace the slow `Tile(bias)` broadcast of the ESAM3 decoder's
cross-attention scores by a constant MatMul in the transposed layout.

In the ESAM3 decoder the cross-attention of every encoder layer
(`cross_attn_image`), of decoder layers (`ca_text`) and of the prompt
(`cross_attend_prompt`) builds its scores as

    scores = MatMul(Q, K^T) + Tile(b),   b [1,8,1,25] -> [1,8,5184,25]

On X90 the Tile that broadcasts the 200-value bias over 5184 queries runs as
`executor_tile_dcache`: 14.7 ms per layer (about 0.55 M elements/ms; measured
in the whole decoder: four of them at 14.7 ms each), the largest single waste
left besides the softmaxes.

The plain solutions do not work on the X90 npucl store: a middle-axis
broadcast Add is not supported (that is why 5_npu_rewrites built the Tile in
the first place), and a 4-D MatMul with the constant on the left is rejected
as an unsupported BatchMatMul.  A MatMul with the dynamic operand on the left
and a 2-D constant on the right is supported (it is the `outer_a_matmul`
pattern already in this graph), so the broadcast is computed transposed:

    out^T[n, m] = sum_k bpad^T[n, k] * onesT[k, m]
    bpad^T = [b^T | 0 ... 0]   [.., N, 16]        onesT [16, M], row 0 = 1
    out    = Transpose(out^T)  [.., M, N]

The first row of onesT is 1 and its other 15 rows are 0, so every output
entry is `1*b + 0` -- the bias itself, bit for bit.  The original Add
(scores + bcast) is kept, so the graph computes exactly the same values in
the same order; only the Tile is replaced by Transpose + MatMul + Transpose.

usage: 5c_fold_bias_tile.py <in.onnx> <out.onnx>
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
m = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
g = m.graph
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
          for v in list(g.value_info) + list(g.input) + list(g.output)}
inits = {i.name: i for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
cons = {}
for n in g.node:
    for i in n.input:
        cons.setdefault(i, []).append(n)


def const(name, arr):
    g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(arr), name))
    return name


done = 0
for n in list(g.node):
    if n.op_type != "Tile" or "bc_tile" not in n.name:
        continue
    out = n.output[0]
    users = cons.get(out, [])
    if len(users) != 1 or users[0].op_type != "Add":
        continue
    add = users[0]
    other = [i for i in add.input if i != out]
    if len(other) != 1:
        continue
    mm = prod.get(other[0])
    if mm is None or mm.op_type != "MatMul":
        continue
    out_shape = shapes.get(out)
    bias = n.input[0]
    if not out_shape or shapes.get(bias) != out_shape[:-2] + [1, out_shape[-1]]:
        continue
    nd = len(out_shape)
    M, N = out_shape[-2], out_shape[-1]
    tag = "bcast_" + n.name.split("_")[-1]
    swap = list(range(nd))
    swap[-2], swap[-1] = swap[-1], swap[-2]
    ones = np.zeros((16, M), np.float32)
    ones[0, :] = 1.0
    zeros = np.zeros(out_shape[:-2] + [N, 15], np.float32)
    nodes = [
        helper.make_node("Transpose", [bias], [tag + "_bt"], name=tag + "_bt", perm=swap),
        helper.make_node("Concat", [tag + "_bt", const(tag + "_z", zeros)], [tag + "_bpad"], name=tag + "_bpad", axis=-1),
        helper.make_node("MatMul", [tag + "_bpad", const(tag + "_ones", ones)], [tag + "_t"], name=tag + "_m"),
        helper.make_node("Transpose", [tag + "_t"], [tag + "_out"], name=tag + "_out", perm=swap),
    ]
    index = list(g.node).index(n)
    for j, node in enumerate(nodes):
        g.node.insert(index + j, node)
    add.input[list(add.input).index(out)] = tag + "_out"
    g.node.remove(n)
    done += 1
del g.value_info[:]
onnx.save(m, dst)
print(f"replaced {done} bias Tiles by transposed constant MatMuls; nodes now {len(g.node)}")
