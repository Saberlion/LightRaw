"""Shake Reduction (FFTformer) for X90, attempt 3: channel mean via a 1x1 Conv.

Attempt 2's MatMul ([1,C] x [C,H*W]) failed the X90 cube check
(`CheckBatchMatMulCubeSupport failed` — M=1).

A 1x1 Conv with weight ones(C)/C and ONE output channel computes exactly the
channel mean over C for every pixel:  y[1,1,H,W] = (1/C) * sum_c x[1,c,H,W].
Replaces every ReduceMean(axes=[1], keepdims=1) of the LN chains, shape stays
[1,1,H,W]. The talk of the rest of the chain (leading-dim broadcast Sub/Mul,
Sqrt, Div, gamma/beta [1,C,1,1]) is left untouched.

Also: FFN gain Mul [288,2304,80]*[288,1,80] -> Tile(gain)+same-shape Mul.

usage: 3_x90_conv_mean.py <shake_fix_sim.onnx> <out.onnx> [golden_dir]"""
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
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}

new_nodes, new_inits, drop = [], [], set()
stats = collections.Counter()


def axes_of(n):
    a = next((a for a in n.attribute if a.name == "axes"), None)
    if a is not None:
        return [int(v) for v in a.ints]
    if len(n.input) > 1 and n.input[1] in inits:
        return [int(v) for v in np.asarray(inits[n.input[1]]).reshape(-1)]
    return None


for n in nodes:
    if n.op_type == "ReduceMean" and axes_of(n) == [1] and len(shapes.get(n.input[0], [])) == 4:
        x = n.input[0]
        _, C, H, W = shapes[x]
        w = np.full((1, C, 1, 1), 1.0 / C, np.float32)
        wn = numpy_helper.from_array(w, n.output[0] + "_x90cm_w")
        new_inits.append(wn)
        new_nodes.append(helper.make_node("Conv", [x, wn.name], [n.output[0]], name=n.name + "_x90_conv_mean",
                                          kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1]))
        drop.add(n.name)
        stats["conv_mean"] += 1
        continue

    if n.op_type == "Mul" and n.name.endswith("_gain"):
        act, gain = n.input
        shp = shapes.get(act, [])
        gs = shapes.get(gain, []) or (list(np.asarray(inits[gain]).shape) if gain in inits else [])
        if len(shp) == 3 and len(gs) == 3 and gs[1] == 1 and gs[0] == shp[0] and gs[2] == shp[2]:
            # Tile would be constant-folded by OMG into a 212 MB initializer per block
            # (the model then fails to save). Transpose the leading dims instead so the
            # gain broadcast becomes a leading-dim broadcast, which the store accepts.
            g3 = n.name + "_x90_g3"
            new_inits.append(numpy_helper.from_array(np.asarray(inits[gain], np.float32).reshape(1, shp[0], shp[2]), g3))
            new_nodes.append(helper.make_node("Transpose", [act], [n.output[0] + "_x90_ta"], name=n.name + "_x90_ta", perm=[1, 0, 2]))
            new_nodes.append(helper.make_node("Mul", [n.output[0] + "_x90_ta", g3], [n.output[0] + "_x90_tm"], name=n.name + "_x90_mul"))
            new_nodes.append(helper.make_node("Transpose", [n.output[0] + "_x90_tm"], [n.output[0]], name=n.name + "_x90_tb", perm=[1, 0, 2]))
            drop.add(n.name)
            stats["gain_transpose"] += 1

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

graph = helper.make_graph(order, model.graph.name, list(model.graph.input), list(model.graph.output),
                          initializer=[i for i in list(model.graph.initializer) + new_inits if i.name in produced])
out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-shake-x90-cm")
onnx.checker.check_model(out)
onnx.save(out, dst)
print("rewrites:", dict(stats), "nodes", len(nodes), "->", len(order))

if golden:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    x = np.fromfile(golden + "/input.bin", np.float32).reshape(1, 3, 384, 384)
    s = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    o = s.run(None, {s.get_inputs()[0].name: x})[0].astype(np.float64).ravel()
    r = np.fromfile(golden + "/golden_0.bin", np.float32).astype(np.float64)
    print("vs golden: cos %.8f maxdiff %.6f" % (float(r @ o / (np.linalg.norm(r) * np.linalg.norm(o))), float(np.abs(r - o).max())))
