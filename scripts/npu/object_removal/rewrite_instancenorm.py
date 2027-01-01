"""Rewrite ONNX InstanceNormalization into standard ops (Mate 80 NPUCL lacks the
instancenorm kernel). Rank-aware: normalize over dims [2..rank-1] (spatial), for
each (N,C). Uses Sqrt+Div (Rsqrt is not in opset 18).
usage: rewrite_osor_in.py <in.onnx> <out.onnx> [check]
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
do_check = len(sys.argv) > 3
m = onnx.load(src)
try:
    inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
    shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None
                       for d in v.type.tensor_type.shape.dim]
              for v in list(inf.graph.value_info) + list(inf.graph.input)}
except Exception:
    shapes = {}
g = m.graph
opset = max((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), default=13)

def const(name, arr):
    g.initializer.append(numpy_helper.from_array(np.asarray(arr), name))
    return name

def reducemean(inp, out, axes_list, p):
    # opset >= 18 takes axes as a second input; older opsets use an attribute.
    if opset >= 18:
        ax = const(p + inp + "_axes", np.array(axes_list, np.int64))
        return helper.make_node("ReduceMean", [inp, ax], [out], keepdims=1)
    return helper.make_node("ReduceMean", [inp], [out], axes=axes_list, keepdims=1)

new_nodes = []
cnt = 0
ranks = {}
for n in g.node:
    if n.op_type != "InstanceNormalization":
        new_nodes.append(n)
        continue
    x, s, b = n.input[0], n.input[1], n.input[2]
    eps = next((a.f for a in n.attribute if a.name == "epsilon"), 1e-5)
    y = n.output[0]
    sh = shapes.get(x)
    rank = len(sh) if sh else 4
    if rank < 3:
        rank = 4
    ranks[rank] = ranks.get(rank, 0) + 1
    p = f"in{cnt}_"
    axes_list = list(range(2, rank))
    eps_c = const(p+"eps", np.array(eps, np.float32))
    shp = const(p+"shp", np.array([1, -1] + [1]*(rank-2), np.int64))
    mean=p+"mean"; cent=p+"cent"; sq=p+"sq"; var=p+"var"; ve=p+"ve"; std=p+"std"
    norm=p+"norm"; sb=p+"sb"; bb=p+"bb"; sc=p+"sc"
    # numerically stable centered form: var = E[(x-mean)^2]. (Affine y=x*A+B and
    # var=E[x^2]-mean^2 variants were tried; on Mate 80 all decomposition forms inflate
    # subgraph memory ~1.4GB for large feature maps, so form does not solve the memory.)
    nn = [
        reducemean(x, mean, axes_list, p),
        helper.make_node("Sub", [x, mean], [cent]),
        helper.make_node("Mul", [cent, cent], [sq]),
        reducemean(sq, var, axes_list, p),
        helper.make_node("Add", [var, eps_c], [ve]),
        helper.make_node("Sqrt", [ve], [std]),
        helper.make_node("Div", [cent, std], [norm]),
        helper.make_node("Reshape", [s, shp], [sb]),
        helper.make_node("Reshape", [b, shp], [bb]),
        helper.make_node("Mul", [norm, sb], [sc]),
        helper.make_node("Add", [sc, bb], [y]),
    ]
    new_nodes.extend(nn)
    cnt += 1
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
onnx.save(m, dst)
print(f"rewrote {cnt} InstanceNormalization; ranks={ranks}; nodes now {len(g.node)}")

if do_check:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    rng = np.random.default_rng(3)
    a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    feeds = {}
    for i in a.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in i.shape]
        feeds[i.name] = rng.standard_normal(shape).astype(np.float32)
    ya = a.run(None, feeds); yb = b.run(None, feeds)
    for k, (u, v) in enumerate(zip(ya, yb)):
        u = u.astype(np.float64).ravel(); v = v.astype(np.float64).ravel()
        cos = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30))
        print(f"out{k}: cos {cos:.8f} maxdiff {np.abs(u-v).max():.6f} meanabs {np.abs(u-v).mean():.6f}")
