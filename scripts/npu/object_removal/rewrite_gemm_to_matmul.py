"""Convert every Gemm(A,B,C,alpha,beta,transA,transB) to MatMul(+transposes)+Add so
the Mate 80 LLMLoraAFusionPass (which crashes on the UNet) sees no Gemm nodes.
usage: rewrite_gemm_to_matmul.py <in.onnx> <out.onnx>
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
inits = {i.name: i for i in g.initializer}
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
      for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
for i in g.initializer:
    sh.setdefault(i.name, list(i.dims))

def const(name, arr, dt=np.int64):
    g.initializer.append(numpy_helper.from_array(np.asarray(arr, dt), name))
    return name

new_nodes = []
cnt = 0
for n in g.node:
    if n.op_type != "Gemm":
        new_nodes.append(n)
        continue
    attrs = {a.name: (a.i if a.type == onnx.AttributeProto.INT else a.f) for a in n.attribute}
    transA = int(attrs.get("transA", 0)); transB = int(attrs.get("transB", 0))
    alpha = float(attrs.get("alpha", 1.0)); beta = float(attrs.get("beta", 1.0))
    A, B = n.input[0], n.input[1]
    C = n.input[2] if len(n.input) > 2 else None
    p = f"gm{cnt}_"
    # materialize transposed constant weights; for dynamic operands insert Transpose
    def operand(name, trans, perm):
        if not trans:
            return name
        if name in inits:
            w = numpy_helper.to_array(inits[name]).astype(np.float32)
            wt = np.ascontiguousarray(w.T)
            tn = p + name.replace(".", "_") + "_T"
            g.initializer.append(numpy_helper.from_array(wt, tn))
            return tn
        tn = p + name + "_t"
        new_nodes.append(helper.make_node("Transpose", [name], [tn], perm=perm))
        return tn
    A2 = operand(A, transA, [1, 0])
    B2 = operand(B, transB, [1, 0])
    mm = p + "mm"
    new_nodes.append(helper.make_node("MatMul", [A2, B2], [mm]))
    out = mm
    if alpha != 1.0:
        an = p + "alpha"; g.initializer.append(numpy_helper.from_array(np.array([alpha], np.float32), an))
        sc = p + "scaled"; new_nodes.append(helper.make_node("Mul", [mm, an], [sc])); out = sc
    if C is not None and beta != 0.0:
        if beta != 1.0:
            bn = p + "beta"; g.initializer.append(numpy_helper.from_array(np.array([beta], np.float32), bn))
            cb = p + "cb"; new_nodes.append(helper.make_node("Mul", [C, bn], [cb])); C = cb
        ad = p + "add"; new_nodes.append(helper.make_node("Add", [out, C], [ad])); out = ad
    # rename final output to original
    if out != n.output[0]:
        new_nodes.append(helper.make_node("Identity", [out], [n.output[0]]))
    cnt += 1
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
onnx.save(m, dst)
print(f"converted {cnt} Gemm -> MatMul+Add; nodes now {len(g.node)}")