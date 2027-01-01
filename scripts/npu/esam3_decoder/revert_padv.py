"""Undo the XE90-only V-pad-128 (pass_p/p2) in an ESAM3 stage for Mate 80 (~X90),
where plain N=32 attn@V is ~2x faster (micro: 11.2 vs 21.7 ms). Traces each padv_mm
MatMul back through Reshape/Transpose/Reshape to the V-projection Gemm, removes the
4x column repetition from its weight/bias, restores N=32 reshapes, and replaces the
padv_mm+Slice with a plain N=32 MatMul.
usage: revert_padv.py <in.onnx> <out.onnx>
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
inits = {i.name: i for i in g.initializer}
by_out = {o: n for n in g.node for o in n.output}
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
      for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
for i in g.initializer:
    sh.setdefault(i.name, list(i.dims))

def set_init(name, arr):
    if name in inits:
        inits[name].CopyFrom(numpy_helper.from_array(arr, name))
    else:
        ni = numpy_helper.from_array(arr, name); g.initializer.append(ni); inits[name] = ni

def reshape_shape(n):
    return list(numpy_helper.to_array(inits[n.input[1]]))

cnt = 0
drop = set()
redirect = {}
for n in list(g.node):
    if n.op_type != "MatMul" or "padv_mm" not in n.name:
        continue
    v = n.input[1]
    if sh.get(v, [None])[-1] != 128:
        continue
    r2 = by_out.get(v)
    if r2 is None or r2.op_type != "Reshape":
        continue
    t = by_out.get(r2.input[0])
    if t is None or t.op_type != "Transpose":
        continue
    r1 = by_out.get(t.input[0])
    if r1 is None or r1.op_type != "Reshape":
        continue
    gemm = by_out.get(r1.input[0])
    if gemm is None or gemm.op_type != "Gemm" or gemm.input[1] not in inits:
        continue
    w = numpy_helper.to_array(inits[gemm.input[1]])
    if w.ndim != 2 or w.shape[1] % 128:
        continue
    heads = w.shape[1] // 128
    # undo 4x repetition: keep first 32 columns of each 128-block
    w32 = w.reshape(w.shape[0], heads, 128)[:, :, :32].reshape(w.shape[0], heads * 32)
    set_init(gemm.input[1], np.ascontiguousarray(w32))
    if len(gemm.input) > 2 and gemm.input[2] in inits:
        b = numpy_helper.to_array(inits[gemm.input[2]])
        b32 = b.reshape(heads, 128)[:, :32].reshape(heads * 32)
        set_init(gemm.input[2], np.ascontiguousarray(b32))
    # restore N=32 reshape shapes
    s1 = reshape_shape(r1); s1[-1] = 32
    set_init(r1.input[1], np.array(s1, np.int64))
    s2 = reshape_shape(r2); s2[-1] = 32
    set_init(r2.input[1], np.array(s2, np.int64))
    # plain MatMul N=32 replacing padv_mm; the Slice (named n.name originally) is dropped
    plain = helper.make_node("MatMul", [n.input[0], v], [n.output[0]], name=n.name + "_plain")
    n.output[0] = n.output[0]  # keep
    # find the Slice that consumes padv_mm output and redirect its output to plain output
    sl = next((x for x in g.node if x.op_type == "Slice" and n.output[0] in x.input), None)
    drop.add(n.name)
    if sl is not None:
        drop.add(sl.name)
        redirect[sl.output[0]] = n.output[0]
    g.node.append(plain)
    cnt += 1

new_nodes = []
for n in g.node:
    if n.name in drop:
        continue
    n.input[:] = [redirect.get(i, i) for i in n.input]
    new_nodes.append(n)
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
onnx.save(m, dst)
print(f"reverted {cnt} padv_mm to plain N=32; nodes now {len(g.node)}")