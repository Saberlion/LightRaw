"""Squeeze single-head 4D attention ([1,1,M,K] BatchMatMul + Softmax + attn@V) to 2D
MatMul, which the Mate 80 NPUCL supports (the 4D [1,1,...] BatchMatMul falls back to
CPU). Numerically identical for batch=1, head=1.
usage: rewrite_osor_attn.py <in.onnx> <out.onnx> [check]
"""
import sys
import os
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
do_check = len(sys.argv) > 3
m = onnx.load(src)
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
      for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
g = m.graph
prod = {o: n for n in g.node for o in n.output}
cons = {}
for n in g.node:
    for i in n.input:
        cons.setdefault(i, []).append(n)

def const(name, arr):
    g.initializer.append(numpy_helper.from_array(np.asarray(arr, np.int64), name))
    return name

def is4single(s):
    return s and len(s) == 4 and s[0] == 1 and s[1] == 1 and all(isinstance(d, int) for d in s)

# identify attention trios: Softmax with 4D [1,1,M,N] input, producer MatMul, consumer MatMul
trios = {}
for n in g.node:
    if n.op_type != "Softmax":
        continue
    s = sh.get(n.input[0])
    if not is4single(s):
        continue
    qk = prod.get(n.input[0])
    av = next((x for x in cons.get(n.output[0], []) if x.op_type == "MatMul"), None)
    if qk is None or qk.op_type != "MatMul" or av is None:
        continue
    q4, k4 = qk.input[0], qk.input[1]
    v4 = av.input[1]
    sq, sk, sv = sh.get(q4), sh.get(k4), sh.get(v4)
    if not (is4single(sq) and is4single(sk) and is4single(sv)):
        continue
    M, K = sq[2], sq[3]
    N = sk[3]
    D = sv[3]
    trios[n.name] = (qk, n, av, M, K, N, D)

replace = {}   # old node name -> list of new nodes
redirect = {}  # old tensor -> new tensor
cnt = 0
for smname, (qk, sm, av, M, K, N, D) in trios.items():
    p = f"attn{cnt}_"
    q4, k4 = qk.input[0], qk.input[1]
    v4 = av.input[1]
    q2 = p+"q2"; k2 = p+"k2"; scores2 = p+"scores2"; attn2 = p+"attn2"; v2 = p+"v2"; out2 = p+"out2"; out4 = p+"out4"
    nn = [
        helper.make_node("Reshape", [q4, const(p+"sq2", [M, K])], [q2]),
        helper.make_node("Reshape", [k4, const(p+"sk2", [K, N])], [k2]),
        helper.make_node("MatMul", [q2, k2], [scores2]),
        helper.make_node("Softmax", [scores2], [attn2], axis=-1),
        helper.make_node("Reshape", [v4, const(p+"sv2", [M, D])], [v2]),
    ]
    # attn@V: MatMul(attn2[M,N], v2[M,D]) has k=M; Mate 80 rejects k>9000 -> split-K.
    if M > 9000:
        csz = int(os.environ.get("ATTN_CSZ", "4608"))
        parts = []
        c0 = 0
        ci = 0
        while c0 < M:
            c1 = min(M, c0 + csz)
            a_s = p+f"as{ci}"; v_s = p+f"vs{ci}"; pt = p+f"pt{ci}"
            nn.append(helper.make_node("Slice", [attn2, const(p+f"ac0_{ci}",[c0]), const(p+f"ac1_{ci}",[c1]), const(p+f"aax_{ci}",[1])], [a_s]))
            nn.append(helper.make_node("Slice", [v2, const(p+f"vc0_{ci}",[c0]), const(p+f"vc1_{ci}",[c1]), const(p+f"vax_{ci}",[0])], [v_s]))
            nn.append(helper.make_node("MatMul", [a_s, v_s], [pt]))
            parts.append(pt)
            c0 = c1; ci += 1
        acc = parts[0]
        for j in range(1, len(parts)):
            nxt = p+f"sum{j}"
            nn.append(helper.make_node("Add", [acc, parts[j]], [nxt]))
            acc = nxt
        nn.append(helper.make_node("Identity", [acc], [out2]))
    else:
        nn.append(helper.make_node("MatMul", [attn2, v2], [out2]))
    nn += [
        helper.make_node("Reshape", [out2, const(p+"so4", [1, 1, M, D])], [out4]),
    ]
    replace[qk.name] = nn
    replace[sm.name] = []
    replace[av.name] = []
    redirect[av.output[0]] = out4
    cnt += 1

new_nodes = []
for n in g.node:
    if n.name in replace:
        new_nodes.extend(replace[n.name])
        continue
    n.input[:] = [redirect.get(i, i) for i in n.input]
    new_nodes.append(n)
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
onnx.save(m, dst)
print(f"squeezed {cnt} single-head attention trios to 2D; nodes now {len(g.node)}")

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
