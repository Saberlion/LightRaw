"""DepthAnything3 rewrite pipeline (rebuilt 2026-12-29):
  1. 5D->4D attention head split: Reshape [1,N,3,H,D] -> Transpose [2,0,3,1,4]
     -> Gather(axis 0) x3  becomes  Reshape [N,3,H,D] -> Transpose [1,0,2,3]
     -> Gather x3 -> Reshape [1,N,H,D] -> Transpose [0,2,1,3]  (original output layout).
  2. GELU: Erf-based 0.5x(1+Erf(x/sqrt2)) -> tanh approximation
     0.5x(1+tanh(sqrt(2/pi)(x+0.044715 x^3)))  (Erf is not supported by the NPU store).
  3. split the FFN fc2 Gemm [N,4096] x [4096,1024] + bias along K into
     `parts` slices, each MatMul/Gemm on [N,1024] x [1024,1024], summed.
     On X90 the single [N,4096]x[4096,1024] matmul runs as executor_batchmatmul_cube
     at ~0.71 TFLOPS (16.1 ms) while the K=1024 pieces run ~2x faster.

usage: da3_rewrite.py <in.onnx> <out.onnx> [splitk: 0|2|4]"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
parts = int(sys.argv[3]) if len(sys.argv) > 3 else 0
m = onnx.load(src)
g = m.graph
shapes = {v.name: [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]
          for v in list(g.value_info) + list(g.input) + list(g.output)}
inits = {i.name: i for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
cons = {}
for n in g.node:
    for i in n.input:
        cons.setdefault(i, []).append(n)


def const(name, arr):
    g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(arr), name))
    return name


def reshape_const(arr):
    return numpy_helper.from_array(np.array(arr, np.int64))


# ---------------------------------------------------------------- 1. 5D -> 4D
def is_perm(n, perm):
    return n.op_type == "Transpose" and [a for a in n.attribute if a.name == "perm" and list(a.ints) == perm]


n4d = 0
for tr in list(g.node):
    if not is_perm(tr, [2, 0, 3, 1, 4]):
        continue
    rsp = prod[tr.input[0]]
    assert rsp.op_type == "Reshape"
    out5 = shapes[tr.output[0]]  # [3, 1, H, N, D]
    H, N, D = out5[2], out5[3], out5[4]
    gathers = cons.get(tr.output[0], [])
    assert len(gathers) == 3 and all(x.op_type == "Gather" and x.attribute[0].i == 0 for x in gathers), [x.op_type for x in gathers]
    # Reshape output [1,N,3,H,D] -> [N,3,H,D]
    assert shapes[rsp.output[0]] == [1, N, 3, H, D], shapes[rsp.output[0]]
    new_shape = const(f"da3_4d_shape_{n4d}", np.array([N, 3, H, D], np.int64))
    rsp.input[1] = new_shape
    # Transpose perm [1,0,2,3]: [N,3,H,D] -> [3,N,H,D]
    for a in tr.attribute:
        if a.name == "perm":
            del a.ints[:]
            a.ints.extend([1, 0, 2, 3])
    # Gather stays; its output [N,H,D] gets Reshape [1,N,H,D] + Transpose [0,2,1,3]
    for gi, ga in enumerate(gathers):
        orig = ga.output[0]
        mid = orig + "_g4"
        ga.output[0] = mid
        rs = helper.make_node("Reshape", [mid, const(f"da3_4d_s_{n4d}_{gi}", np.array([1, N, H, D], np.int64))], [mid + "_r"], name=f"da3_4d_rs_{n4d}_{gi}")
        tp = helper.make_node("Transpose", [mid + "_r"], [orig], name=f"da3_4d_tp_{n4d}_{gi}", perm=[0, 2, 1, 3])
        idx = list(g.node).index(ga)
        g.node.insert(idx + 1, rs)
        g.node.insert(idx + 2, tp)
    n4d += 1
assert n4d == 24, n4d

# ---------------------------------------------------------------- 2. GELU
C_TANH = 0.7978845608028654
C_COEF = 0.044715
ngelu = 0
for gn in list(g.node):
    if gn.op_type != "Mul" or not gn.name.startswith("node_gelu"):
        continue
    a, b = gn.input
    pa, pb = prod.get(a), prod.get(b)
    # phi = the input produced by a Mul with a 0.5 scalar; x = the other
    if pa is not None and pa.op_type == "Mul" and any(i in inits and numpy_helper.to_array(inits[i]).size == 1 and abs(float(numpy_helper.to_array(inits[i]).reshape(-1)[0]) - 0.5) < 1e-6 for i in pa.input):
        phi, x = pa, b
    elif pb is not None and pb.op_type == "Mul" and any(i in inits and numpy_helper.to_array(inits[i]).size == 1 and abs(float(numpy_helper.to_array(inits[i]).reshape(-1)[0]) - 0.5) < 1e-6 for i in pb.input):
        phi, x = pb, a
    else:
        continue
    # walk back: Mul(0.5) <- Add(1) <- Erf <- Div(sqrt2) <- x
    chain = [gn, phi]
    cur = phi
    for _ in range(4):
        nxt = [i for i in cur.input if i in prod]
        assert len(nxt) == 1, (cur.name, cur.input)
        cur = prod[nxt[0]]
        chain.append(cur)
        if cur.op_type == "Div":
            break
    assert chain[-1].op_type == "Div", [n.op_type for n in chain]
    assert [n.op_type for n in chain] == ["Mul", "Mul", "Add", "Erf", "Div"], [n.op_type for n in chain]
    insert_at = min(list(g.node).index(n) for n in chain)
    for n in chain:
        g.node.remove(n)
    idx = insert_at
    tag = f"tanhgelu_{ngelu}"
    nodes = [
        helper.make_node("Mul", [x, x], [tag + "_x2"], name=tag + "_x2"),
        helper.make_node("Mul", [tag + "_x2", x], [tag + "_x3"], name=tag + "_x3"),
        helper.make_node("Mul", [tag + "_x3", const(tag + "_c1", np.array(C_COEF, np.float32))], [tag + "_t1"], name=tag + "_t1"),
        helper.make_node("Add", [x, tag + "_t1"], [tag + "_t2"], name=tag + "_t2"),
        helper.make_node("Mul", [tag + "_t2", const(tag + "_c2", np.array(C_TANH, np.float32))], [tag + "_t3"], name=tag + "_t3"),
        helper.make_node("Tanh", [tag + "_t3"], [tag + "_t4"], name=tag + "_t4"),
        helper.make_node("Add", [tag + "_t4", const(tag + "_c3", np.array(1.0, np.float32))], [tag + "_t5"], name=tag + "_t5"),
        helper.make_node("Mul", [tag + "_t5", const(tag + "_c4", np.array(0.5, np.float32))], [tag + "_t6"], name=tag + "_t6"),
        helper.make_node("Mul", [x, tag + "_t6"], [gn.output[0]], name=tag + "_out"),
    ]
    for k, node in enumerate(nodes):
        g.node.insert(idx + k, node)
    ngelu += 1
assert ngelu == 24, ngelu

# ---------------------------------------------------------------- 3. split-K fc2
nsplit = 0
if parts:
    gelu_outs = {n.output[0] for n in g.node if n.name.startswith("tanhgelu_") and n.name.endswith("_out")}
    for fc in list(g.node):
        if fc.op_type != "Gemm" or fc.input[0] not in gelu_outs:
            continue
        x = fc.input[0]
        B = numpy_helper.to_array(inits[fc.input[1]]).astype(np.float32)
        C = numpy_helper.to_array(inits[fc.input[2]]).astype(np.float32) if len(fc.input) > 2 else None
        K, N = B.shape
        assert K % parts == 0
        el = K // parts
        insert_at = list(g.node).index(fc)
        new_nodes = []
        outs = []
        for i in range(parts):
            wi = const(f"da3_fc2_w_{nsplit}_{i}", B[i * el:(i + 1) * el])
            sl = helper.make_node("Slice", [x, const(f"da3_fc2_ks_{nsplit}_{i}", np.array([i * el], np.int64)),
                                            const(f"da3_fc2_ke_{nsplit}_{i}", np.array([(i + 1) * el], np.int64)),
                                            const(f"da3_fc2_ax_{nsplit}_{i}", np.array([1], np.int64))],
                                  [f"da3_fc2_x_{nsplit}_{i}"], name=f"da3_fc2_sl_{nsplit}_{i}")
            new_nodes.append(sl)
            out = f"da3_fc2_p_{nsplit}_{i}"
            if i == parts - 1 and C is not None:
                new_nodes.append(helper.make_node("Gemm", [f"da3_fc2_x_{nsplit}_{i}", wi, fc.input[2]], [out], name=f"da3_fc2_g_{nsplit}_{i}"))
            else:
                new_nodes.append(helper.make_node("MatMul", [f"da3_fc2_x_{nsplit}_{i}", wi], [out], name=f"da3_fc2_m_{nsplit}_{i}"))
            outs.append(out)
        cur = outs[0]
        for i in range(1, parts):
            nm = fc.output[0] if i == parts - 1 else f"da3_fc2_a_{nsplit}_{i}"
            new_nodes.append(helper.make_node("Add", [cur, outs[i]], [nm], name=f"da3_fc2_add_{nsplit}_{i}"))
            cur = nm
        g.node.remove(fc)
        for k, node in enumerate(new_nodes):
            g.node.insert(insert_at + k, node)
        nsplit += 1
    assert nsplit == 24, nsplit

del g.value_info[:]
onnx.save(m, dst)
print(f"4d rewrites {n4d}, gelu {ngelu}, fc2 split-K {nsplit} x {parts}")
