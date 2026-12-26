"""Shake Reduction for X90: keep the hand-written LayerNorm (X90's compiler
has no LayerNormalization kernel for these shapes) and make the FFN gain
multiplication a form its store accepts.

The light FFN form (1_fix.py) multiplies [B, N, 80] by a [B, 1, 80] gain.
X90's host compiler reports that Mul as unsupported. This script reshapes the
activation to [1, B, N, 80] and multiplies by a [1, B, 1, 80] constant, the
same broadcast pattern as the per-channel scales the store does accept.

usage: 4_x90_gain.py <in.onnx> <out.onnx> [golden_dir]
       (in: the simplified model before 3_layernorm.py)"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
golden = sys.argv[3] if len(sys.argv) > 3 else None
model = onnx.load(src)
inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
          for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
nodes = list(model.graph.node)
by_out = {o: n for n in nodes for o in n.output}
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
new_nodes, new_inits, drop = [], [], set()


def add_init(name, values, dtype):
    new_inits.append(numpy_helper.from_array(np.ascontiguousarray(np.asarray(values, dtype)), name))


count = 0
for n in nodes:
    if not (n.name.endswith("_gain") and n.op_type == "Mul"):
        continue
    act, gain_name = n.input
    gain = inits.get(gain_name)
    if gain is None or gain.ndim != 3 or gain.shape[1] != 1 or act not in shapes:
        continue
    B, N, width = gain.shape[0], shapes[act][1], gain.shape[2]
    p = n.name + "_x90_"
    add_init(p + "s4", [1, B, N, width], np.int64)
    add_init(p + "s3", [B, N, width], np.int64)
    add_init(p + "g4", gain.reshape(1, B, 1, width), np.float32)
    r1, m = p + "r1", p + "m"
    new_nodes.append(helper.make_node("Reshape", [act, p + "s4"], [r1], name=p + "reshape_in"))
    new_nodes.append(helper.make_node("Mul", [r1, p + "g4"], [m], name=p + "mul4"))
    new_nodes.append(helper.make_node("Reshape", [m, p + "s3"], [n.output[0]], name=p + "reshape_out"))
    drop.add(n.name)
    count += 1

kept = [n for n in nodes if n.name not in drop] + new_nodes
order, produced = [], {i.name for i in list(model.graph.initializer) + new_inits} | {i.name for i in model.graph.input}
pending = list(kept)
while pending:
    rest = []
    for n in pending:
        if all(i == "" or i in produced for i in n.input):
            order.append(n)
            produced.update(n.output)
        else:
            rest.append(n)
    if len(rest) == len(pending):
        raise SystemExit("unresolved tensors: " + ", ".join(sorted({i for n in rest for i in n.input if i and i not in produced})[:5]))
    pending = rest
graph = helper.make_graph(order, model.graph.name, list(model.graph.input), list(model.graph.output),
                          initializer=[i for i in list(model.graph.initializer) + new_inits if i.name in produced])
out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-shake-x90")
onnx.save(out, dst)
print("gain multiplications rewritten:", count, "nodes", len(nodes), "->", len(order))

if golden:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    x = np.fromfile(golden + "/input.bin", np.float32).reshape(1, 3, 384, 384)
    sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    y = sess.run(None, {"input": x})[0].astype(np.float64).ravel()
    r = np.fromfile(golden + "/golden_0.bin", np.float32).astype(np.float64)
    print("vs original golden: cos %.8f maxdiff %.6f" % (float(r @ y / (np.linalg.norm(r) * np.linalg.norm(y))), float(np.abs(r - y).max())))
