"""Shake Reduction (FFTformer) for X90: two op forms the X90 npucl store rejects.

Probed on the X90 (CANN 9.2, target omc, shapes as in the model):

* `ReduceMean` over axis 1 of a 4-D [1,C,H,W] tensor -> not supported
  (`ReduceMean` over the last axis is fine).
* `Mul` with a broadcast over a middle axis: [288,2304,80] * [288,1,80] ->
  not supported (leading-dim broadcast [1,1,80] and same-shape are fine).

Rewrites (all 110 LayerNorm chains and 54 gain Muls):

1. LayerNorm: the hand-written chain stays (X90's store has no
   LayerNormalization op), but it is evaluated on the NHWC layout where the
   normalised axis is the last one:
     Transpose(0,2,3,1) -> ReduceMean(axis=3) -> Sub -> Mul(sq) ->
     ReduceMean(axis=3) -> Add(eps) -> Sqrt -> Div(1, sqrt) -> Mul ->
     Mul(gamma[1,1,1,C]) -> Add(beta[1,1,1,C]) -> Transpose(0,3,1,2)
2. gain Mul: Tile([288,1,80] -> [288,2304,80]) then same-shape Mul.

usage: 1_x90_rewrite.py <shake_fix_sim.onnx> <out.onnx> [golden_dir]"""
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
by_name = {n.name: n for n in nodes}
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}

new_nodes, new_inits, drop = [], [], set()
stats = collections.Counter()


def mk_init(name, arr):
    new_inits.append(numpy_helper.from_array(np.ascontiguousarray(np.asarray(arr, np.float32)), name))
    return name


for n in nodes:
    # ---------------- LayerNorm chains by their consistent node names
    if n.op_type == "ReduceMean" and n.name.endswith("/ReduceMean"):
        p = n.name[: -len("/ReduceMean")]
        try:
            sub = by_name[p + "/Sub"]; sq = by_name[p + "/Mul_1"]; var = by_name[p + "/ReduceMean_1"]
            add = by_name[p + "/Add"]; sqr = by_name[p + "/Sqrt"]; div = by_name[p + "/Div"]
            m2 = by_name[p + "/Mul_2"]; m3 = by_name[p + "/Mul_3"]; a1 = by_name[p + "/Add_1"]
        except KeyError:
            stats["skip_pattern"] += 1
            continue
        x = n.input[0]
        out_name = a1.output[0]
        shp = shapes.get(x, [])
        if len(shp) != 4:
            stats["skip_shape"] += 1
            continue
        C = shp[1]
        eps = float(np.asarray(inits[add.input[1]] if add.input[1] in inits else inits[add.input[0]]).reshape(-1)[0])
        one = float(np.asarray(inits[div.input[0]] if div.input[0] in inits else inits[div.input[1]]).reshape(-1)[0])
        gamma = m3.input[1] if m3.input[1] in inits else m3.input[0]
        beta = a1.input[1] if a1.input[1] in inits else a1.input[0]
        g = np.asarray(inits[gamma], np.float32).reshape(1, 1, 1, C)
        b = np.asarray(inits[beta], np.float32).reshape(1, 1, 1, C)
        gname = mk_init(out_name + "_x90_g", g)
        bname = mk_init(out_name + "_x90_b", b)
        ename = mk_init(out_name + "_x90_eps", [eps])
        oname = mk_init(out_name + "_x90_one", [one])
        t = out_name + "_x90_"
        nn = [
            helper.make_node("Transpose", [x], [t + "t1"], name=t + "t1n", perm=[0, 2, 3, 1]),
            helper.make_node("ReduceMean", [t + "t1"], [t + "rm"], name=t + "rmn", axes=[3], keepdims=1),
            helper.make_node("Sub", [t + "t1", t + "rm"], [t + "sub"], name=t + "subn"),
            helper.make_node("Mul", [t + "sub", t + "sub"], [t + "sq"], name=t + "sqn"),
            helper.make_node("ReduceMean", [t + "sq"], [t + "var"], name=t + "varn", axes=[3], keepdims=1),
            helper.make_node("Add", [t + "var", ename], [t + "add"], name=t + "addn"),
            helper.make_node("Sqrt", [t + "add"], [t + "sqrt"], name=t + "sqrtn"),
            helper.make_node("Div", [oname, t + "sqrt"], [t + "div"], name=t + "divn"),
            helper.make_node("Mul", [t + "sub", t + "div"], [t + "m2"], name=t + "m2n"),
            helper.make_node("Mul", [t + "m2", gname], [t + "m3"], name=t + "m3n"),
            helper.make_node("Add", [t + "m3", bname], [t + "a1"], name=t + "a1n"),
            helper.make_node("Transpose", [t + "a1"], [out_name], name=t + "t2n", perm=[0, 3, 1, 2]),
        ]
        new_nodes.extend(nn)
        drop.update({n.name, sub.name, sq.name, var.name, add.name, sqr.name, div.name, m2.name, m3.name, a1.name})
        stats["layernorm_x90"] += 1
        continue

    # ---------------- FFN gain Mul: [288,2304,80] * [288,1,80]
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
            continue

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
out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-shake-x90")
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
