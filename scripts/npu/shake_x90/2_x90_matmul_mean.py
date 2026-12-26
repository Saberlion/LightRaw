"""Shake Reduction (FFTformer) for X90, attempt 2: mean via MatMul.

Attempt 1 (1_x90_rewrite.py) moved the LayerNorm chain to NHWC so the channel
axis is last; that compiled to RmsNorm (not in the X90 store) and the
trailing-dim broadcast Sub ([1,H,W,C] - [1,H,W,1]) is unsupported too.

X90's npucl store does support:
  * broadcast over leading dims (x [1,C,H,W] - mean [1,1,H,W], * gamma [1,C,1,1])
  * MatMul
  * Reshape, Sqrt, Div, Mul, Add, Tile
and does NOT support ReduceMean over axis 1.

So: keep the original NCHW chain; replace the two ReduceMean(axes=[1]) of each
LayerNorm by  mean = Reshape(MatMul(ones[1,C]/C, Reshape(x,[C,H*W])), [1,1,H,W]).
And replace the 54 FFN gain Muls ([288,2304,80]*[288,1,80], middle-axis
broadcast) by Tile(gain -> [288,2304,80]) + same-shape Mul.

usage: 2_x90_matmul_mean.py <shake_fix_sim.onnx> <out.onnx> [golden_dir]"""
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
        outn = n.output[0]
        t = outn + "_x90mm_"
        scale = numpy_helper.from_array(np.full((1, C), 1.0 / C, np.float32), t + "ones")
        shp1 = numpy_helper.from_array(np.array([C, H * W], np.int64), t + "s1")
        shp2 = numpy_helper.from_array(np.array([1, 1, H, W], np.int64), t + "s2")
        new_inits.extend([scale, shp1, shp2])
        new_nodes += [
            helper.make_node("Reshape", [x, shp1.name], [t + "xr"], name=t + "rs1"),
            helper.make_node("MatMul", [scale.name, t + "xr"], [t + "m"], name=t + "mm"),
            helper.make_node("Reshape", [t + "m", shp2.name], [outn], name=t + "rs2"),
        ]
        drop.add(n.name)
        stats["mm_mean"] += 1
        continue

    if n.op_type == "Mul" and n.name.endswith("_gain"):
        act, gain = n.input
        shp = shapes.get(act, [])
        gs = shapes.get(gain, []) or (list(np.asarray(inits[gain]).shape) if gain in inits else [])
        if len(shp) == 3 and len(gs) == 3 and gs[1] == 1 and gs[0] == shp[0] and gs[2] == shp[2]:
            reps = numpy_helper.from_array(np.array([1, shp[1], 1], np.int64), n.name + "_x90_reps")
            new_inits.append(reps)
            new_nodes.append(helper.make_node("Tile", [gain, reps.name], [n.output[0] + "_x90_tiled"], name=n.name + "_x90_tile"))
            new_nodes.append(helper.make_node("Mul", [act, n.output[0] + "_x90_tiled"], [n.output[0]], name=n.name + "_x90_mul"))
            drop.add(n.name)
            stats["gain_tile"] += 1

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
out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-shake-x90-mm")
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
