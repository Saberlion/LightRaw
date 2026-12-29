"""Shake Reduction XE90: run the encoder_level3 LayerNorms in the token-major
3-D layout instead of the NHWC 4-D layout.

The graph from 3_layernorm.py applies the 36 LayerNormalizations on
`[1, 96, 96, 192]` (NCHW -> Transpose[0,2,3,1] -> LN -> Transpose[0,3,1,2]).
On XE90 the compiler runs an LN over a 4-D `[1,96,96,192]` tensor with
`executor_layernorm_w_perf` (measured 15.7 ms for this shape, 35 of them in
the model = 515 ms).

Flattening H,W and transposing to the token-major `[1, 9216, 192]` view gives
the same LayerNorm (normalises the last dim, 192 channels) but the compiler
selects `executor_layernorm_last_dim_nd` (about 6 ms), and the whole model
drops from 4.33 s to 3.87 s on XE90.  Host ORT output is bit-identical.

Pattern replaced (one per LN):
  Transpose[0,2,3,1] (x [N,C,H,W] -> [N,H,W,C]) -> LN -> Transpose[0,3,1,2] -> [N,C,H,W]
becomes
  Reshape [N,C,H*W] -> Transpose[0,2,1] -> [N,H*W,C] -> LN -> Transpose[0,2,1]
    -> Reshape [N,C,H,W]

usage: 6_ln3d_tokens.py <in.onnx> <out.onnx> [e3|all]
  e3  (default) only the 36 encoder_level3 `[1,96,96,192]` LayerNorms;
      this reproduces the graph that runs in 3.87 s on XE90.
  all all LayerNorms that match the Transpose[0,2,3,1] ... Transpose[0,3,1,2]
      pattern.
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "e3"
m = onnx.load(src)
m = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
g = m.graph
shapes = {v.name: [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]
          for v in list(g.value_info) + list(g.input) + list(g.output)}
prod = {o: n for n in g.node for o in n.output}
cons = {}
for n in g.node:
    for x in n.input:
        cons.setdefault(x, []).append(n)


def perm_of(n):
    return list(next(a.ints for a in n.attribute if a.name == "perm"))


done = 0
for n in list(g.node):
    if n.op_type != "LayerNormalization":
        continue
    t1 = prod.get(n.input[0])
    if t1 is None or t1.op_type != "Transpose" or perm_of(t1) != [0, 2, 3, 1]:
        continue
    x = t1.input[0]
    sx = shapes.get(x)
    if not sx or len(sx) != 4 or not all(isinstance(d, int) and d > 0 for d in sx):
        continue
    if mode == "e3" and shapes.get(n.input[0]) != [1, 96, 96, 192]:
        continue
    outs = cons.get(n.output[0], [])
    if len(outs) != 1 or outs[0].op_type != "Transpose" or perm_of(outs[0]) != [0, 3, 1, 2]:
        continue
    t2 = outs[0]
    N, C, H, W = sx
    tag = "ln3d_" + n.name.split("/")[-1].replace("ReduceMean_ln", str(done))
    sh_r = numpy_helper.from_array(np.array([N, C, H * W], np.int64), tag + "_sh_r")
    sh_o = numpy_helper.from_array(np.array([N, C, H, W], np.int64), tag + "_sh_o")
    g.initializer.extend([sh_r, sh_o])
    eps = next((a.f for a in n.attribute if a.name == "epsilon"), None)
    new = [
        helper.make_node("Reshape", [x, tag + "_sh_r"], [tag + "_r"], name=tag + "_rs1"),
        helper.make_node("Transpose", [tag + "_r"], [tag + "_t"], name=tag + "_tp1", perm=[0, 2, 1]),
        helper.make_node("LayerNormalization", [tag + "_t", n.input[1], n.input[2]], [tag + "_y"], name=tag + "_ln",
                         axis=-1, **({"epsilon": eps} if eps is not None else {})),
        helper.make_node("Transpose", [tag + "_y"], [tag + "_ty"], name=tag + "_tp2", perm=[0, 2, 1]),
        helper.make_node("Reshape", [tag + "_ty", tag + "_sh_o"], [t2.output[0]], name=tag + "_rs2"),
    ]
    i = min(list(g.node).index(q) for q in (t1, n, t2))
    g.node.remove(t1)
    g.node.remove(n)
    g.node.remove(t2)
    for k, nd in enumerate(new):
        g.node.insert(i + k, nd)
    done += 1
del g.value_info[:]
onnx.save(m, dst)
print(f"moved {done} LayerNormalization nodes to the token-major 3-D view; nodes now {len(g.node)}")
