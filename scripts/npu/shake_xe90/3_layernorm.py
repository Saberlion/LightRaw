"""Shake Reduction (FFTformer) for the NPU, step 3: LayerNorm as one operator.

The export normalizes over the channel axis with a hand-written chain
(ReduceMean over axis 1, subtract, square, ReduceMean, add eps, sqrt, divide,
scale, bias). On XE90 a whole-graph `.om` computes these chains wrongly (the
NPU output of the model has cos 0.008 against the reference) while the ONNX
LayerNormalization operator is exact. Every chain is replaced by

    Transpose(0,2,3,1) -> LayerNormalization(axis=-1) -> Transpose(0,3,1,2)

usage: 3_layernorm.py <in.onnx> <out.onnx> [golden_dir] [--3d-shapes CxH,CxH | --3d-all]

--3d-shapes / --3d-all use an equivalent form for the listed input shapes (channels x height):

    Reshape -> [1,C,H*W] -> Transpose(0,2,1) -> LayerNormalization(axis=2) -> Transpose -> Reshape

Measured on XE90 (2026-12-28, `permute_micro.py`): faster for C=192,H=96 (3.7 vs 17.7 ms per
LayerNorm round trip), slower for the other shapes of this model."""
import collections
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
golden = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else None
use3d = None  # None: never; "all": every block; otherwise a set of (channels, height)
for i, a in enumerate(sys.argv):
    if a == "--3d-all":
        use3d = "all"
    elif a == "--3d-shapes":
        use3d = {tuple(int(v) for v in s.split("x")) for s in sys.argv[i + 1].split(",")}
model = onnx.load(src)
inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
          for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
nodes = list(model.graph.node)
by_out = {o: n for n in nodes for o in n.output}
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        cons[i].append(n)
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
drop, new_nodes, new_inits = set(), [], []
stats = collections.Counter()


def const(name):
    return inits.get(name)


def axes_of(n):
    a = next((a for a in n.attribute if a.name == "axes"), None)
    if a is not None:
        return [int(v) for v in a.ints]
    c = const(n.input[1]) if len(n.input) > 1 else None
    return None if c is None else [int(v) for v in c.reshape(-1)]


def one(nodes_, op, predicate):
    unique = list({id(n): n for n in nodes_}.values())  # a node is listed once per input
    hits = [n for n in unique if n.op_type == op and predicate(n)]
    return hits[0] if len(hits) == 1 else None


for mean in nodes:
    if mean.op_type != "ReduceMean" or axes_of(mean) != [1] or mean.name in drop:
        continue
    x = mean.input[0]
    if len(shapes.get(x, [])) != 4:
        continue
    sub = one(cons[mean.output[0]], "Sub", lambda n: x in n.input)
    if sub is None:
        stats["skip_sub"] += 1
        continue
    xm = sub.output[0]
    sq = one(cons[xm], "Mul", lambda n: list(n.input) == [xm, xm])
    if sq is None:
        stats["skip_square"] += 1
        continue
    var = one(cons[sq.output[0]], "ReduceMean", lambda n: axes_of(n) == [1])
    if var is None:
        stats["skip_var"] += 1
        continue
    add = one(cons[var.output[0]], "Add", lambda n: const(n.input[0]) is not None or const(n.input[1]) is not None)
    sqrt = one(cons[add.output[0]], "Sqrt", lambda n: True) if add is not None else None
    if sqrt is None:
        stats["skip_sqrt"] += 1
        continue
    eps = const(add.input[0]) if const(add.input[0]) is not None else const(add.input[1])
    eps = float(np.asarray(eps).reshape(-1)[0])
    # normalised = xm / std  (as Div, or Mul by a reciprocal)
    norm = None
    for c in cons[xm]:
        if c.name in drop:
            continue
        if c.op_type == "Div" and sqrt.output[0] in c.input:
            norm = c.output[0]
            drop.add(c.name)
        elif c.op_type == "Mul" and sqrt.output[0] not in c.input:
            other = c.input[0] if c.input[1] == xm else c.input[1]
            producer = by_out.get(other)
            if producer is not None and producer.op_type == "Reciprocal" and producer.input[0] == sqrt.output[0]:
                norm = c.output[0]
                drop.update({c.name, producer.name})
            elif producer is not None and producer.op_type == "Div" and const(producer.input[0]) is not None and producer.input[1] == sqrt.output[0]:
                norm = c.output[0]
                drop.update({c.name, producer.name})
    if norm is None:
        stats["skip_norm"] += 1
        continue
    scale_mul = one(cons[norm], "Mul", lambda n: const(n.input[0]) is not None or const(n.input[1]) is not None)
    if scale_mul is None:
        stats["skip_scale"] += 1
        continue
    weight = scale_mul.input[0] if const(scale_mul.input[0]) is not None else scale_mul.input[1]
    bias_add = one(cons[scale_mul.output[0]], "Add", lambda n: const(n.input[0]) is not None or const(n.input[1]) is not None)
    if bias_add is None:
        stats["skip_bias"] += 1
        continue
    bias = bias_add.input[0] if const(bias_add.input[0]) is not None else bias_add.input[1]
    out_name = bias_add.output[0]
    w_name, b_name = out_name + "_ln_w", out_name + "_ln_b"
    new_inits.append(numpy_helper.from_array(np.asarray(const(weight), np.float32).reshape(-1), w_name))
    new_inits.append(numpy_helper.from_array(np.asarray(const(bias), np.float32).reshape(-1), b_name))
    t1, y, t2 = out_name + "_ln_t1", out_name + "_ln_y", out_name + "_ln_t2"
    _, c_ch, hh, ww = [int(v) for v in shapes[x]]
    if use3d == "all" or (isinstance(use3d, set) and (c_ch, hh) in use3d):
        # [1,C,H,W] -> [1,C,H*W] -> [1,H*W,C] -> LayerNorm over the last axis -> back
        s_in, s_out = out_name + "_ln_s3", out_name + "_ln_s4"
        new_inits.append(numpy_helper.from_array(np.array([1, c_ch, hh * ww], np.int64), s_in))
        new_inits.append(numpy_helper.from_array(np.array([1, c_ch, hh, ww], np.int64), s_out))
        r_in, r_out = out_name + "_ln_r1", out_name + "_ln_r2"
        new_nodes.append(onnx.helper.make_node("Reshape", [x, s_in], [r_in], name=mean.name + "_ln_r1"))
        new_nodes.append(onnx.helper.make_node("Transpose", [r_in], [t1], perm=[0, 2, 1], name=mean.name + "_ln_t1"))
        new_nodes.append(onnx.helper.make_node("LayerNormalization", [t1, w_name, b_name], [y], axis=-1, epsilon=eps, name=mean.name + "_ln"))
        new_nodes.append(onnx.helper.make_node("Transpose", [y], [t2], perm=[0, 2, 1], name=mean.name + "_ln_t2"))
        new_nodes.append(onnx.helper.make_node("Reshape", [t2, s_out], [out_name], name=mean.name + "_ln_r2"))
        stats["layer_norm_3d"] += 1
    else:
        new_nodes.append(onnx.helper.make_node("Transpose", [x], [t1], perm=[0, 2, 3, 1], name=mean.name + "_ln_t1"))
        new_nodes.append(onnx.helper.make_node("LayerNormalization", [t1, w_name, b_name], [y], axis=-1, epsilon=eps, name=mean.name + "_ln"))
        new_nodes.append(onnx.helper.make_node("Transpose", [y], [out_name], perm=[0, 3, 1, 2], name=mean.name + "_ln_t2"))
    drop.update({mean.name, sub.name, sq.name, var.name, add.name, sqrt.name, scale_mul.name, bias_add.name})
    stats["layer_norm"] += 1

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
                               initializer=[i for i in list(model.graph.initializer) + new_inits if i.name in produced])
out = onnx.helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-shake-ln")
onnx.checker.check_model(out)
onnx.save(out, dst)
print("rewrites:", dict(stats), "nodes", len(nodes), "->", len(order))

import onnxruntime as ort  # noqa: E402
ort.set_default_logger_severity(3)
x = np.fromfile(golden + "/input.bin", np.float32).reshape(1, 3, 384, 384) if golden else np.random.default_rng(0).uniform(-2, 2, (1, 3, 384, 384)).astype(np.float32)
new = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
o = new.run(None, {new.get_inputs()[0].name: x})[0].astype(np.float64).ravel()
if golden:
    r = np.fromfile(golden + "/golden_0.bin", np.float32).astype(np.float64)
    print("vs original golden: cos %.8f maxdiff %.6f" % (float(r @ o / (np.linalg.norm(r) * np.linalg.norm(o))), float(np.abs(r - o).max())))
