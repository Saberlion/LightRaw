"""Replace LayerNormalization(axis=-1) with a MatMul-ones mean/variance decomposition
so the Mate 80 NPU (which crashes generating the shake LayerNorm kernels) only sees
MatMul/Sub/Mul/Rsqrt/Add ops with working kernels. Mean and variance along the last
axis C use MatMul(x, ones[C,1]) (k=C<9000, no split-K). Mirrors the OSOR InstanceNorm
MatMul-ones technique that ran fully on NPU.
usage: rewrite_layernorm_matmulones.py <in.onnx> <out.onnx>
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
      for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
for i in g.initializer:
    sh.setdefault(i.name, list(i.dims))

def const(name, arr, dt=np.float32):
    g.initializer.append(numpy_helper.from_array(np.asarray(arr, dt), name))
    return name

new_nodes = []
cnt = 0
for n in g.node:
    if n.op_type != "LayerNormalization":
        new_nodes.append(n)
        continue
    attrs = {a.name: (a.i if a.type == onnx.AttributeProto.INT else a.f) for a in n.attribute}
    axis = int(attrs.get("axis", -1))
    eps = float(attrs.get("epsilon", 1e-5))
    x = n.input[0]
    scale = n.input[1] if len(n.input) > 1 and n.input[1] else None
    bias = n.input[2] if len(n.input) > 2 and n.input[2] else None
    xs = sh.get(x)
    if axis != -1 or not xs or xs[-1] is None:
        new_nodes.append(n)  # only handle last-axis with known C
        continue
    C = xs[-1]
    p = f"ln{cnt}_"
    ones = const(p + "ones", np.ones((C, 1), np.float32))
    invC = const(p + "invC", np.array([1.0 / C], np.float32))
    epsn = const(p + "eps", np.array([eps], np.float32))
    mean_raw = p + "mean_raw"; mean = p + "mean"
    new_nodes.append(helper.make_node("MatMul", [x, ones], [mean_raw]))
    new_nodes.append(helper.make_node("Mul", [mean_raw, invC], [mean]))
    centered = p + "centered"
    new_nodes.append(helper.make_node("Sub", [x, mean], [centered]))
    sq = p + "sq"
    new_nodes.append(helper.make_node("Mul", [centered, centered], [sq]))
    var_raw = p + "var_raw"; var = p + "var"
    new_nodes.append(helper.make_node("MatMul", [sq, ones], [var_raw]))
    new_nodes.append(helper.make_node("Mul", [var_raw, invC], [var]))
    var_eps = p + "var_eps"; std = p + "std"
    new_nodes.append(helper.make_node("Add", [var, epsn], [var_eps]))
    new_nodes.append(helper.make_node("Sqrt", [var_eps], [std]))
    norm = p + "norm"
    new_nodes.append(helper.make_node("Div", [centered, std], [norm]))
    out = norm
    if scale is not None:
        sc = p + "scaled"; new_nodes.append(helper.make_node("Mul", [norm, scale], [sc])); out = sc
    if bias is not None:
        bb = p + "biased"; new_nodes.append(helper.make_node("Add", [out, bias], [bb])); out = bb
    if out != n.output[0]:
        new_nodes.append(helper.make_node("Identity", [out], [n.output[0]]))
    cnt += 1
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
onnx.save(m, dst)
print(f"replaced {cnt} LayerNormalization with MatMul-ones decomposition; nodes now {len(g.node)}")