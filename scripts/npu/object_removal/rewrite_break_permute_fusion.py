"""Break the PermuteMatmulFusionPass crash on Mate 80: the pass only fuses Transpose
perm 0132 with a following MatMul; the UNet multi-head attention uses 0213 and the
pass crashes (Signal 6) instead of falling back. Insert an identity Mul(x,1.0) after
every non-0132 4D Transpose so no Transpose+MatMul fusion is attempted.
usage: rewrite_unet_break_fusion.py <in.onnx> <out.onnx>
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
one = numpy_helper.from_array(np.array([1.0], np.float32), "bf_one")
g.initializer.append(one)
new_nodes = []
cnt = 0
for n in g.node:
    new_nodes.append(n)
    if n.op_type == "Transpose":
        perm = list(next(a.ints for a in n.attribute if a.name == "perm"))
        if len(perm) == 4 and perm != [0, 1, 3, 2]:
            orig = n.output[0]
            tmp = f"bf{cnt}_t"
            n.output[0] = tmp
            new_nodes.append(helper.make_node("Mul", [tmp, "bf_one"], [orig]))
            cnt += 1
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
onnx.save(m, dst)
print(f"inserted {cnt} identity Mul after non-0132 4D Transpose; nodes now {len(g.node)}")