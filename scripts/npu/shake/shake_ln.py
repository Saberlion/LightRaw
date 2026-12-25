"""Feasibility probe for Shake Reduction (FFTformer) on the NPU.

Step 1: simplify the export (folds the 1525 Constant nodes).
Step 2: replace every hand-written LayerNorm
          ReduceMean -> Sub -> Mul -> ReduceMean -> Add(eps) -> Sqrt -> Div -> Mul(w) -> Add(b)
        with a single ONNX LayerNormalization operator (the NPUCL store has
        LayerNormalization but not the Reshape/ReduceMean chain).
usage: shake_ln.py <model.onnx> <out.onnx>"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.setrecursionlimit(200000)
import onnxsim  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
sim, ok = onnxsim.simplify(m)
print("simplify ok=", ok, len(m.graph.node), "->", len(sim.graph.node))
g = sim.graph
nodes = list(g.node)
by_out = {o: n for n in nodes for o in n.output}
inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
consts = {n.output[0]: numpy_helper.to_array(a.t) for n in nodes if n.op_type == "Constant" for a in n.attribute if a.name == "value"}


def const(name):
    return inits.get(name, consts.get(name))


def producer(name):
    return by_out.get(name)


def consumers(name):
    return [n for n in nodes if name in n.input]


def axes_of(n):
    a = next((a for a in n.attribute if a.name == "axes"), None)
    if a is not None:
        return [int(v) for v in a.ints]
    c = const(n.input[1]) if len(n.input) > 1 else None
    return None if c is None else [int(v) for v in c.reshape(-1)]


stats = collections.Counter()
replaced_outputs = {}
drop = set()
for sq_root in nodes:
    if sq_root.op_type != "Sqrt":
        continue
    add = producer(sq_root.input[0])
    if add is None or add.op_type != "Add":
        continue
    eps = const(add.input[1])
    if eps is None or eps.size != 1:
        continue
    rm2 = producer(add.input[0])
    if rm2 is None or rm2.op_type != "ReduceMean":
        continue
    sq = producer(rm2.input[0])
    if sq is None or sq.op_type not in ("Mul", "Pow"):
        continue
    xm = producer(sq.input[0])
    if xm is None or xm.op_type != "Sub":
        continue
    rm1 = producer(xm.input[1])
    if rm1 is None or rm1.op_type != "ReduceMean" or rm1.input[0] != xm.input[0]:
        continue
    x = xm.input[0]
    # norm = xm / sqrt  (Div) or xm * Reciprocal(sqrt)
    divs = [n for n in consumers(sq_root.output[0]) if n.op_type == "Div" and xm.output[0] in n.input]
    if not divs:
        recips = [n for n in consumers(sq_root.output[0]) if n.op_type == "Reciprocal"]
        for rec in recips:
            divs += [n for n in consumers(rec.output[0]) if n.op_type == "Mul" and xm.output[0] in n.input]
        # every Reciprocal of this sqrt feeds a replacement, so all of them go
        drop.update(r.name for r in recips)
    if not divs:
        stats["sqrt chain without Div (reciprocal form)"] += 1
        continue
    div = divs[0]
    norm = div.output[0]
    muls = [n for n in consumers(norm) if n.op_type == "Mul" and (const(n.input[0]) is not None or const(n.input[1]) is not None)]
    if not muls:
        stats["norm without scale Mul"] += 1
        continue
    mul = muls[0]
    w = mul.input[0] if const(mul.input[0]) is not None else mul.input[1]
    adds = [n for n in consumers(mul.output[0]) if n.op_type == "Add" and (const(n.input[0]) is not None or const(n.input[1]) is not None)]
    if not adds:
        # scale only (no bias): output of the Mul
        out_name = mul.output[0]
        bias_name = None
    else:
        add2 = adds[0]
        out_name = add2.output[0]
        bias_name = add2.input[0] if const(add2.input[0]) is not None else add2.input[1]
        drop.add(add2.name)
    axes = axes_of(rm1) or axes_of(rm2)
    if axes is None:
        stats["no axes"] += 1
        continue
    ln = helper.make_node(
        "LayerNormalization",
        [x, w] + ([bias_name] if bias_name else []),
        [out_name],
        axis=axes[0] if axes == list(range(axes[0], axes[0] + len(axes))) else -len(axes),
        epsilon=float(eps.reshape(-1)[0]),
        name="/ln_fix/LayerNormalization_%d" % stats["replaced"],
    )
    nodes[nodes.index(sq_root)] = ln
    drop.update({add.name, rm2.name, sq.name, xm.name, rm1.name, div.name, mul.name})
    stats["replaced"] += 1
nodes = [n for n in nodes if n.name not in drop]
print("LayerNorm:", dict(stats))
out = helper.make_graph(nodes, g.name, list(g.input), list(g.output), initializer=list(g.initializer))
model = helper.make_model(out, opset_imports=list(sim.opset_import), producer_name="lightraw-shake-ln")
onnx.checker.check_model(model)
onnx.save(model, dst)
print("saved", dst, "nodes", len(nodes))
