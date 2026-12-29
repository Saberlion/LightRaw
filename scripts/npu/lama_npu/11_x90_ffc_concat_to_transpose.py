"""X90: inside every FFC block of LaMa two Concats along the width axis merge
96-wide rows of two tensors and run as `executor_concat_nd` at about 3.3 ms
each (72 per model: 238 ms of a 1232 ms run, 2026-12-29 per-kernel profile):

    cat1 = [Transpose(rr) | Transpose(ri)]   rr, ri: [1, C, 96, 49]
    cat2 = [p | q]                           p, q: channel halves of ReLU [1, 384, 49, 96]

Both only arrange values (the following MatMul contracts over the merged
axis), so each is replaced by a Transpose that produces exactly the same
memory layout, and the MatMul inputs are unchanged value by value:

    cat1[c, f, part*96 + h] = (rr if part == 0 else ri)[c, h, f]
          -> Concat(rr, ri, axis 2) [1, C, 192, 49]  (whole blocks, fast)
             -> Transpose [0, 1, 3, 2]      [1, C, 49, 192]
    cat2[c, f, part*96 + w] = relu[part*192 + c, f, w]
          -> Reshape relu [2, 192, 49, 96] -> Transpose [1, 2, 0, 3] -> [192, 49, 2, 96]

The cat2 transpose moves the outermost axis inward and is not fast either
(about 1.7 ms each), but still cheaper than the Concat.  Reordering the conv's
output channels so that only the two middle axes swap made no difference
(1061 ms), and keeping the Concat with 4-D MatMuls was slower (1121-1136 ms).

Splitting the MatMul's constant instead (x @ W[:k] + y @ W[k:]) gives the same
accuracy against the fp32 reference (56.9 dB with steps 9 + 10) and was not
faster in the whole model than these Transposes.

usage: 11_x90_ffc_concat_to_transpose.py <in.onnx> <out.onnx>"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
inf = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
g = m.graph
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(inf.graph.value_info) + list(inf.graph.input)}
nodes = list(g.node)
consumers = {}
for n in nodes:
    for i in n.input:
        consumers.setdefault(i, []).append(n)
producer = {o: n for n in nodes for o in n.output}


def const(name, arr):
    g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(arr), name))
    return name


def is_transpose(n, perm):
    return n.op_type == "Transpose" and list(next(a.ints for a in n.attribute if a.name == "perm")) == perm


def replace(old, new):
    index = list(g.node).index(old)
    g.node.remove(old)
    for k, node in enumerate(new):
        g.node.insert(index + k, node)


done = {"cat1": 0, "cat2": 0}
for n in nodes:
    if n.op_type != "Concat" or len(n.input) != 2 or not n.name.startswith("ffc_"):
        continue
    axis = next(a.i for a in n.attribute if a.name == "axis")
    rs = consumers[n.output[0]]
    if axis != 3 or len(rs) != 1 or rs[0].op_type != "Reshape":
        continue
    tag = n.name
    if n.name.endswith("_cat1"):
        trr, tri = n.input
        a, b = producer[trr], producer[tri]
        assert is_transpose(a, [0, 1, 3, 2]) and is_transpose(b, [0, 1, 3, 2]), n.name
        rr, ri = a.input[0], b.input[0]  # the MatMul outputs [1, C, 96, 49]
        assert producer[rr].op_type == producer[ri].op_type == "MatMul" and producer[rr].input[0] == producer[ri].input[0], n.name
        # Concat(rr, ri, axis 2) then one transpose equals [Transpose(rr) | Transpose(ri)]
        replace(n, [helper.make_node("Concat", [rr, ri], [tag + "_h"], name=tag + "_h", axis=2),
                    helper.make_node("Transpose", [tag + "_h"], [n.output[0]], name=tag + "_t", perm=[0, 1, 3, 2])])
        g.node.remove(a)
        g.node.remove(b)
        done["cat1"] += 1
    elif n.name.endswith("_cat2"):
        p, q = n.input
        sp, sq = producer[p], producer[q]
        assert sp.op_type == "Slice" and sq.op_type == "Slice" and sp.input[0] == sq.input[0], n.name
        relu = sp.input[0]
        N, C2, F, W = shapes[relu]
        assert C2 == 2 * shapes[p][1] and [N, C2 // 2, F, W] == shapes[p] and N == 1, (n.name, shapes[relu])
        # (part, c, f, w) -> (c, f, part, w): one transpose, the same layout as [p | q] along w
        replace(n, [helper.make_node("Reshape", [relu, const(tag + "_s4", np.array([2, C2 // 2, F, W], np.int64))], [tag + "_r4"], name=tag + "_r4"),
                    helper.make_node("Transpose", [tag + "_r4"], [tag + "_t4"], name=tag + "_t4", perm=[1, 2, 0, 3]),
                    helper.make_node("Reshape", [tag + "_t4", const(tag + "_s3", np.array([N, C2 // 2, F, 2 * W], np.int64))], [n.output[0]], name=tag + "_r3")])
        if len(consumers[p]) == 1:
            g.node.remove(sp)
        if len(consumers[q]) == 1:
            g.node.remove(sq)
        done["cat2"] += 1
assert done["cat1"] == done["cat2"] == 36, done
# the declared intermediate shapes are stale after the rewrite: drop them
del g.value_info[:]
onnx.save(m, dst)
print(f"replaced {done['cat1']} cat1 and {done['cat2']} cat2 width concats by transposes; nodes now {len(g.node)}")
