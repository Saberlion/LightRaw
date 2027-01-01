"""Rewrite ONNX InstanceNormalization into standard ops for devices whose NPUCL
lacks the instancenorm kernel (e.g. Kirin9030 / Mate 80).

Key: a rank-3 input [N,C,L] with huge L makes the NPUCL inflate subgraph memory
~16x (1.4GB for an 84MB tensor). Reshaping to a rank-4 BALANCED spatial shape
[N,C,h,w] (h*w=L) before normalizing brings it back to ~169MB. So for rank != 4
we reshape to balanced rank-4, normalize over [2,3], reshape back.

Numerically stable centered form: var = E[(x-mean)^2]; y=(x-mean)/sqrt(var+eps)*s+b.
ReduceMean axes is an attribute for opset<18, a second input for opset>=18.
usage: rewrite_instancenorm.py <in.onnx> <out.onnx> [check]
"""
import sys, math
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

def reducemean(inp, out, axes_list, p, work):
    # Mate 80 NPUCL rejects ReduceMean (both libs) and GlobalAveragePool (NZ). Mean over
    # H,W via two-stage MatMul-ones: reshape [N,C,h,w]->[N*C*h,w], MatMul ones[w,1] (sum
    # over w, k=w<9000), reshape [N*C,h], MatMul ones[h,1] (sum over h, k=h<9000),
    # reshape [N,C,1,1], divide by h*w. Only 2 MatMuls (no split-K node explosion).
    N, C, h, w = work
    NC = N * C
    nodes = []
    f1 = p + out + "_f1"; s1 = p + out + "_s1"; f2 = p + out + "_f2"; s2 = p + out + "_s2"
    onesw = p + out + "_onesw"; onesh = p + out + "_onesh"
    g.initializer.append(numpy_helper.from_array(np.ones((w, 1), np.float32), onesw))
    g.initializer.append(numpy_helper.from_array(np.ones((h, 1), np.float32), onesh))
    nodes.append(helper.make_node("Reshape", [inp, const(p+out+"_sh1", [NC*h, w])], [f1]))
    nodes.append(helper.make_node("MatMul", [f1, onesw], [s1]))
    nodes.append(helper.make_node("Reshape", [s1, const(p+out+"_sh2", [NC, h])], [f2]))
    nodes.append(helper.make_node("MatMul", [f2, onesh], [s2]))
    resh = p + out + "_resh"
    nodes.append(helper.make_node("Reshape", [s2, const(p+out+"_shnc", [N, C, 1, 1])], [resh]))
    Lc = p + out + "_L"
    g.initializer.append(numpy_helper.from_array(np.array(h*w, np.float32), Lc))
    nodes.append(helper.make_node("Div", [resh, Lc], [out]))
    return nodes

def balanced(L):
    for d in range(int(math.isqrt(L)), 0, -1):
        if L % d == 0:
            return d, L // d
    return 1, L

new_nodes = []
cnt = 0
info = {}
for n in g.node:
    if n.op_type != "InstanceNormalization":
        new_nodes.append(n)
        continue
    x, s, b = n.input[0], n.input[1], n.input[2]
    eps = next((a.f for a in n.attribute if a.name == "epsilon"), 1e-5)
    y = n.output[0]
    sh = shapes.get(x) or [1, -1, -1]
    rank = len(sh)
    p = f"in{cnt}_"
    # work in balanced rank-4 to avoid NPUCL rank-3 memory inflation
    if rank == 4 and all(isinstance(d, int) for d in sh):
        xin = x; work = sh; pre = []; post = []
    else:
        N, C = sh[0], sh[1]
        L = 1
        for d in sh[2:]:
            L *= (d if isinstance(d, int) else 1)
        h, w = balanced(L)
        work = [N if isinstance(N, int) else 1, C if isinstance(C, int) else -1, h, w]
        xw = p + "x4"
        pre = [helper.make_node("Reshape", [x, const(p+"sh4", np.array(work, np.int64))], [xw])]
        xin = xw
        post = [helper.make_node("Reshape", [p+"y4", const(p+"shback", np.array(sh, np.int64))], [y])]
    axes_list = [2, 3]
    eps_c = const(p+"eps", np.array(eps, np.float32))
    shp = const(p+"shp", np.array([1, -1, 1, 1], np.int64))
    mean=p+"mean"; cent=p+"cent"; sq=p+"sq"; var=p+"var"; ve=p+"ve"; std=p+"std"
    norm=p+"norm"; sb=p+"sb"; bb=p+"bb"; sc=p+"sc"; y4=p+"y4"
    nn = []
    nn += reducemean(xin, mean, axes_list, p, work)
    nn += [
        helper.make_node("Sub", [xin, mean], [cent]),
        helper.make_node("Mul", [cent, cent], [sq]),
    ]
    nn += reducemean(sq, var, axes_list, p, work)
    nn += [
        helper.make_node("Add", [var, eps_c], [ve]),
        helper.make_node("Sqrt", [ve], [std]),
        helper.make_node("Div", [cent, std], [norm]),
        helper.make_node("Reshape", [s, shp], [sb]),
        helper.make_node("Reshape", [b, shp], [bb]),
        helper.make_node("Mul", [norm, sb], [sc]),
        helper.make_node("Add", [sc, bb], [y4 if post else y]),
    ]
    new_nodes.extend(pre + nn + post)
    info[f"rank{rank}"] = info.get(f"rank{rank}", 0) + 1
    cnt += 1
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
onnx.save(m, dst)
print(f"rewrote {cnt} InstanceNormalization; {info}; nodes now {len(g.node)}")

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
