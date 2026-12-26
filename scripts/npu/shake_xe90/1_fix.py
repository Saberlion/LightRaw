"""Shake Reduction (FFTformer) for the NPU, step 1: two exact rewrites.

On XE90 the device compiler flags only 79 nodes of this model, but they are
spread over the whole graph, so the NPU is split into more than 9 partitions
and the model is rolled back to the CPU. The flagged nodes are

* `ffn/Mul_1` in every block (54): `fwd80 * (gain * scalar)` multiplies a
  [64, 80] constant with a [288, 1, 80] tensor, i.e. both operands broadcast.
  Together with the following two MatMuls the block computes
  `scalar * x @ ((fwd80 * gain[b]) @ inv80)` per window, so the whole chain is
  replaced by one batched MatMul with a precomputed [288, 64, 64] constant and
  a multiplication by the scalar;
* 5-D Transposes [0, 1, 3, 2, 4] (8): rewritten as two 4-D Transposes with
  exact Reshapes in between;
* 17 Reshapes (host operations, left as they are).

usage: 1_fix.py <in.onnx> <out.onnx> [golden_dir]"""
import collections
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
golden = sys.argv[3] if len(sys.argv) > 3 else None
model = onnx.load(src)
inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
          for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
nodes = list(model.graph.node)
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
# weights stored as Constant nodes count as initializers too
for _n in nodes:
    if _n.op_type == "Constant":
        inits[_n.output[0]] = numpy_helper.to_array(next(a.t for a in _n.attribute if a.name == "value"))
by_out = {o: n for n in nodes for o in n.output}
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        cons[i].append(n)

def const_of(name):
    """Follow Identity nodes to the initializer behind them."""
    seen = 0
    while name not in inits and by_out.get(name) is not None and by_out[name].op_type == "Identity" and seen < 8:
        name = by_out[name].input[0]
        seen += 1
    return inits.get(name)

drop, new_nodes, new_inits = set(), [], []
stats = collections.Counter()


def add_init(name, array):
    new_inits.append(numpy_helper.from_array(np.ascontiguousarray(array, np.float32), name))


# ---- 1. the FFN Fourier chain -> one batched MatMul ----
for n in nodes:
    if not n.name.endswith("/ffn/Mul_1") or n.op_type != "Mul":
        continue
    fwd_name, scale_name = n.input
    fwd = const_of(fwd_name)
    scale = by_out.get(scale_name)
    if fwd is None or scale is None or scale.op_type != "Mul":
        stats["ffn_skip"] += 1
        continue
    gain_name, scalar_name = scale.input
    gain = const_of(gain_name)
    if gain is None:
        gain_name, scalar_name = scalar_name, gain_name
        gain = const_of(gain_name)
    if gain is None:
        stats["ffn_skip"] += 1
        continue
    inner = cons[n.output[0]]
    outer = cons[inner[0].output[0]] if len(inner) == 1 else []
    if len(inner) != 1 or inner[0].op_type != "MatMul" or len(outer) != 1 or outer[0].op_type != "MatMul":
        stats["ffn_skip"] += 1
        continue
    inv_name = inner[0].input[1] if inner[0].input[0] == n.output[0] else inner[0].input[0]
    inv = const_of(inv_name)
    x_name = outer[0].input[0] if outer[0].input[1] == inner[0].output[0] else outer[0].input[1]
    if inv is None or x_name not in shapes and False or gain.ndim != 3 or gain.shape[1] != 1 or gain.shape[2] != fwd.shape[1] or inv.shape[0] != fwd.shape[1]:
        stats["ffn_skip"] += 1
        continue
    # out = scalar * (((x @ fwd) * gain[b]) @ inv): the same math as the
    # original chain, but every Mul broadcasts in one direction only and the
    # weights stay as small constants (no per-window kernel has to be stored).
    fwd_t_name = n.name + "_fwd_t"
    add_init(fwd_t_name, np.ascontiguousarray(fwd, np.float32))
    t1, t2, t3 = n.name + "_t1", n.name + "_t2", n.name + "_t3"
    out_name = outer[0].output[0]
    new_nodes.append(onnx.helper.make_node("MatMul", [x_name, fwd_t_name], [t1], name=n.name + "_mm1"))
    new_nodes.append(onnx.helper.make_node("Mul", [t1, gain_name], [t2], name=n.name + "_gain"))
    new_nodes.append(onnx.helper.make_node("MatMul", [t2, inv_name], [t3], name=n.name + "_mm2"))
    new_nodes.append(onnx.helper.make_node("Mul", [t3, scalar_name], [out_name], name=n.name + "_scalar"))
    drop.update({scale.name, n.name, inner[0].name, outer[0].name})
    stats["ffn_chain"] += 1

# ---- 2. 5-D Transpose [0,1,3,2,4] -> two 4-D Transposes ----
for n in nodes:
    if n.op_type != "Transpose" or n.name in drop:
        continue
    perm = list(next(a for a in n.attribute if a.name == "perm").ints)
    shape = shapes.get(n.input[0])
    if perm != [0, 1, 3, 2, 4] or not shape or len(shape) != 5 or any(not isinstance(d, int) for d in shape):
        continue
    b, a, c, d, e = shape  # input [b, a, c, d, e] -> output [b, a, d, c, e]
    out = n.output[0]
    steps = [
        ("Reshape", [b, a, c, d * e]),
        ("Transpose", [0, 1, 3, 2]),
        ("Reshape", [b * a * d, e, c]),
        ("Transpose", [0, 2, 1]),
        ("Reshape", [b, a, d, c, e]),
    ]
    cur = n.input[0]
    for index, (kind, value) in enumerate(steps):
        name = "%s_fd%d" % (out, index)
        if kind == "Reshape":
            sname = name + "_shape"
            new_inits.append(numpy_helper.from_array(np.array(value, np.int64), sname))
            new_nodes.append(onnx.helper.make_node("Reshape", [cur, sname], [name], name="%s_fd%d_r" % (n.name, index)))
        else:
            new_nodes.append(onnx.helper.make_node("Transpose", [cur], [name], perm=value, name="%s_fd%d_t" % (n.name, index)))
        cur = name
    new_nodes[-1].output[0] = out
    drop.add(n.name)
    stats["transpose5d"] += 1

kept = [n for n in nodes if n.name not in drop]
pending = kept + new_nodes
order, produced = [], {i.name for i in list(model.graph.initializer) + new_inits} | {i.name for i in model.graph.input}
while pending:
    rest = []
    for n in pending:
        if all(i == "" or i in produced for i in n.input):
            order.append(n)
            produced.update(n.output)
        else:
            rest.append(n)
    if len(rest) == len(pending):
        raise SystemExit("cycle or missing producer at: " + ", ".join(n.name for n in rest[:3]))
    pending = rest
graph = onnx.helper.make_graph(order, model.graph.name, list(model.graph.input), list(model.graph.output),
                               initializer=list(model.graph.initializer) + new_inits)
out = onnx.helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-shake-fix")
onnx.checker.check_model(out)
onnx.save(out, dst)
print("rewrites:", dict(stats), "nodes", len(nodes), "->", len(order), "added weights MB: %.1f" % (sum(len(i.raw_data) for i in new_inits) / 2**20))

import onnxruntime as ort  # noqa: E402
ort.set_default_logger_severity(3)
x = np.random.default_rng(0).uniform(-2.0, 2.0, (1, 3, 384, 384)).astype(np.float32)
ref = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
new = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
r = ref.run(None, {ref.get_inputs()[0].name: x})[0].astype(np.float64).ravel()
o = new.run(None, {new.get_inputs()[0].name: x})[0].astype(np.float64).ravel()
print("vs original: cos %.8f maxdiff %.6f" % (float(r @ o / (np.linalg.norm(r) * np.linalg.norm(o))), float(np.abs(r - o).max())))
if golden:
    import os
    os.makedirs(golden, exist_ok=True)
    x.tofile(golden + "/input.bin")
    r.astype(np.float32).tofile(golden + "/golden_0.bin")
