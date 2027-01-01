"""Break Mate 80 runtime fusion-pass crashes on the SDXL UNet by inserting identity
Mul(x,1.0) after ops the passes try to fuse: non-0132 4D Transpose (PermuteMatmul-
FusionPass) and MatMul/Gemm (LLMLoraAFusionPass misreads UNet linears as LoRA A).
usage: rewrite_unet_break_lora.py <in.onnx> <out.onnx>
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
g.initializer.append(numpy_helper.from_array(np.array([1.0], np.float32), "bl_one"))
new_nodes = []
cnt = 0
for n in g.node:
    new_nodes.append(n)
    brk = False
    if n.op_type == "Transpose":
        perm = list(next(a.ints for a in n.attribute if a.name == "perm"))
        brk = len(perm) == 4 and perm != [0, 1, 3, 2]
    elif n.op_type in ("MatMul", "Gemm"):
        brk = True
    if brk and n.output[0]:
        orig = n.output[0]
        tmp = f"bl{cnt}_t"
        n.output[0] = tmp
        new_nodes.append(helper.make_node("Mul", [tmp, "bl_one"], [orig]))
        cnt += 1
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
onnx.save(m, dst)
print(f"inserted {cnt} identity Mul (Transpose+MatMul/Gemm); nodes now {len(g.node)}")