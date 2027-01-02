"""Squeeze batch-1 3D MatMul ([1,M,K] x [K,N]) to 2D MatMul + reshapes.

The Mate 80 LLMLoraAFusionPass crashes on a UNet projection in this form even
though the equivalent 2D MatMul runs. The rewrite is numerically identical.
usage: rewrite_batch1_matmul_2d.py <in.onnx> <out.onnx> [check]
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
do_check = "check" in sys.argv[3:] or "check-zero" in sys.argv[3:]
check_zero = "check-zero" in sys.argv[3:]
use_external = "--external" in sys.argv[3:]
m = onnx.load(src, load_external_data=not use_external)
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
      for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
for i in m.graph.initializer:
    sh.setdefault(i.name, list(i.dims))
g = m.graph

def const(name, shape):
    g.initializer.append(numpy_helper.from_array(np.asarray(shape, np.int64), name))
    return name

new_nodes = []
cnt = 0
for n in g.node:
    if n.op_type == "MatMul" and len(n.input) >= 2:
        sa, sb = sh.get(n.input[0]), sh.get(n.input[1])
        so = sh.get(n.output[0])
        if (sa and sb and len(sa) == 3 and len(sb) == 2 and sa[0] == 1
                and all(isinstance(d, int) for d in sa) and all(isinstance(d, int) for d in sb)):
            M, K, N = sa[1], sa[2], sb[1]
            if not so or so == [1, M, N]:
                p = f"b1mm{cnt}_"
                a2, c2 = p + "a2", p + "c2"
                new_nodes.append(helper.make_node("Reshape", [n.input[0], const(p + "sa", [M, K])], [a2], name=p + "reshape_a"))
                new_nodes.append(helper.make_node("MatMul", [a2, n.input[1]], [c2], name=n.name + "_2d"))
                new_nodes.append(helper.make_node("Reshape", [c2, const(p + "so", [1, M, N])], [n.output[0]], name=p + "reshape_c"))
                cnt += 1
                continue
    new_nodes.append(n)
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
# With --external the source weights stay as external references; only the small
# reshape constants are added inline, so the graph never crosses protobuf's 2 GiB limit.
onnx.save(m, dst)
print(f"rewrote {cnt} batch-1 3D MatMul to 2D; nodes now {len(g.node)}")

if do_check:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    rng = np.random.default_rng(7)
    a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    feeds = {}
    for i in a.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in i.shape]
        dtype = np.float16 if i.type == "tensor(float16)" else np.float32
        feeds[i.name] = (np.zeros(shape) if check_zero else rng.standard_normal(shape) * 0.01).astype(dtype)
    ya, yb = a.run(None, feeds), b.run(None, feeds)
    for k, (u, v) in enumerate(zip(ya, yb)):
        uf, vf = u.astype(np.float64).ravel(), v.astype(np.float64).ravel()
        nu, nv = np.linalg.norm(uf), np.linalg.norm(vf)
        cos = 1.0 if nu < 1e-30 and nv < 1e-30 else float(uf @ vf / (nu * nv + 1e-30))
        print(f"out{k}: cos {cos:.8f} maxdiff {np.abs(u-v).max():.6f} "
              f"naninf_src={int((~np.isfinite(u)).sum())} naninf_dst={int((~np.isfinite(v)).sum())}")
