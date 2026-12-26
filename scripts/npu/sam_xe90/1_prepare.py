"""SAM ViT-b encoder: turn the stock dynamically-quantized ONNX export into the
float graph the devices can run, check it with ORT and write golden data.

The stock file (`sam_vit_b_01ec64_encoder.onnx`) is an onnxruntime dynamic
quantization export: 51 DynamicQuantizeLinear, 48 MatMulInteger, 3
ConvInteger. The NPU compilers do not take those operators. Each quantized
linear layer is replaced by its float equivalent:
    x_q, x_scale, x_zp = DynamicQuantizeLinear(x)
    y_i32 = MatMulInteger(x_q, W_q, x_zp, W_zp)      # or ConvInteger
    y     = Cast(y_i32) * (x_scale * W_scale) [+ bias]
becomes
    y     = MatMul(x, W_f)                           # or Conv(x, W_f)
with W_f = (W_q - W_zp) * W_scale. The dynamic input scale cancels
(q(x)*s_x) . (q(W)*s_W) ~ x . W, so the result matches the quantized model up to
the input quantization error, and is closer to the original fp32 model.
LayerNormalization stays as the native ONNX operator (the stock export already
uses it; hand-written ReduceMean chains compute wrong on XE90).

usage: 1_prepare.py <encoder.onnx> <out.onnx> <golden_dir>
"""
import collections
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, shape_inference

sys.setrecursionlimit(200000)
import onnxsim  # noqa: E402

src, dst, golden = sys.argv[1], sys.argv[2], sys.argv[3]
model, ok = onnxsim.simplify(onnx.load(src))
print("simplify ok=", ok, "nodes", len(model.graph.node))
inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
          for v in list(inferred.graph.value_info) + list(inferred.graph.input)}
nodes = list(model.graph.node)
inits = {i.name: i for i in model.graph.initializer}
consts = {n.output[0]: numpy_helper.to_array(a.t) for n in nodes if n.op_type == "Constant" for a in n.attribute if a.name == "value"}
by_out = {o: n for n in nodes for o in n.output}
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        cons[i].append(n)


def const(name):
    if name in inits:
        return numpy_helper.to_array(inits[name])
    return consts.get(name)


drop = set()
new_nodes, new_inits = [], []
stats = collections.Counter()


def dynamic_one():
    """A scalar 1.0 that depends on the model input.

    A batched MatMul whose right operand folds to a constant is placed on the
    device's CPU partition (one CPU island per node); multiplying the constant
    by this scalar keeps the operand dynamic so the MatMul stays on the NPU."""
    name = "/dynamic_one/one"
    if name not in {o for n in new_nodes for o in n.output}:
        inp = model.graph.input[0].name
        cast, mean, zero = "/dynamic_one/cast", "/dynamic_one/mean", "/dynamic_one/zero"
        new_inits.append(numpy_helper.from_array(np.array([0.0], np.float32), zero))
        new_inits.append(numpy_helper.from_array(np.array([1.0], np.float32), "/dynamic_one/one_c"))
        new_nodes.append(helper.make_node("Cast", [inp], [cast], to=onnx.TensorProto.FLOAT, name="/dynamic_one/cast_n"))
        new_nodes.append(helper.make_node("ReduceMean", [cast], [mean], axes=[0, 1, 2, 3], keepdims=0, name="/dynamic_one/mean_n"))
        new_nodes.append(helper.make_node("Mul", [mean, zero], ["/dynamic_one/mul"], name="/dynamic_one/mul_n"))
        new_nodes.append(helper.make_node("Add", ["/dynamic_one/mul", "/dynamic_one/one_c"], [name], name="/dynamic_one/add_n"))
    return name


for n in nodes:
    if n.op_type not in ("MatMulInteger", "ConvInteger"):
        continue
    dql = by_out.get(n.input[0])
    if dql is None or dql.op_type != "DynamicQuantizeLinear":
        stats["skip_no_dql"] += 1
        continue
    x = dql.input[0]
    w_q = np.asarray(const(n.input[1]), np.int32)
    w_zp = np.asarray(const(n.input[3]), np.int32) if len(n.input) > 3 and n.input[3] else np.zeros((), np.int32)
    casts = cons[n.output[0]]
    if len(casts) != 1 or casts[0].op_type != "Cast":
        stats["skip_chain"] += 1
        continue
    cast = casts[0]
    muls = cons[cast.output[0]]
    if len(muls) != 1 or muls[0].op_type != "Mul":
        stats["skip_chain"] += 1
        continue
    mul = muls[0]
    scale_name = mul.input[0] if mul.input[1] == cast.output[0] else mul.input[1]
    scale_node = by_out.get(scale_name)
    if scale_node is None or scale_node.op_type != "Mul" or dql.output[1] not in scale_node.input:
        stats["skip_chain"] += 1
        continue
    w_scale_name = scale_node.input[0] if scale_node.input[1] == dql.output[1] else scale_node.input[1]
    w_scale = const(w_scale_name)
    if w_scale is None:
        stats["skip_chain"] += 1
        continue
    scale = np.asarray(w_scale, np.float32)
    if scale.size == 1:
        w_f = (w_q - w_zp).astype(np.float32) * float(scale.reshape(-1)[0])
    else:  # per-output-channel scale
        w_f = (w_q - w_zp).astype(np.float32) * scale.reshape(-1, *([1] * (w_q.ndim - 1)))
    w_name = n.name + "_w_f32"
    new_inits.append(numpy_helper.from_array(np.ascontiguousarray(w_f, np.float32), w_name))
    if n.op_type == "MatMulInteger":
        new_nodes.append(helper.make_node("MatMul", [x, w_name], [mul.output[0]], name=n.name + "_f32"))
    else:
        new_nodes.append(helper.make_node("Conv", [x, w_name], [mul.output[0]], name=n.name + "_f32",
                                          **{a.name: list(a.ints) for a in n.attribute if a.type == 7}))
    drop.update({dql.name, n.name, cast.name, mul.name, scale_node.name})
    stats[n.op_type] += 1
print("replaced:", dict(stats), "skipped chains are listed above if any")

# Statically quantized constants (relative-position tables feeding Einsum):
# fold DequantizeLinear(const, scale, zp) into a float initializer.
folded = 0
for n in nodes:
    if n.op_type != "DequantizeLinear" or n.name in drop:
        continue
    values = [const(i) for i in n.input]
    if any(v is None for v in values):
        continue
    q, scale, zp = values
    arr = (q.astype(np.int32) - int(np.asarray(zp).reshape(-1)[0])).astype(np.float32) * float(np.asarray(scale).reshape(-1)[0])
    new_inits.append(numpy_helper.from_array(np.ascontiguousarray(arr, np.float32), n.output[0]))
    drop.add(n.name)
    folded += 1
print("folded constant DequantizeLinear:", folded)

# Einsum (relative-position attention) is not in the compiler's op list.
# Every two-operand einsum here is rewritten as Transpose/Unsqueeze -> one
# MatMul (or a broadcast Mul when nothing is contracted) -> Transpose.
einsum_eqs = collections.Counter()


def unsqueeze_node(src, out_name, axes, name):
    """Unsqueeze for opset 13-20, where `axes` is an input (int64)."""
    axes_name = name + "_axes"
    new_inits.append(numpy_helper.from_array(np.array(axes, np.int64), axes_name))
    return helper.make_node("Unsqueeze", [src, axes_name], [out_name], name=name)


for n in nodes:
    if n.op_type != "Einsum" or n.name in drop:
        continue
    eq = next(a.s for a in n.attribute if a.name == "equation").decode()
    einsum_eqs[eq] += 1
    lhs, out = eq.replace(" ", "").split("->")
    a_lab, b_lab = lhs.split(",")
    if len(set(a_lab)) != len(a_lab) or len(set(b_lab)) != len(b_lab):
        raise SystemExit("unsupported einsum (repeated label): " + eq)
    contracted = [c for c in a_lab if c in b_lab and c not in out]
    shared = [l for l in out if l in a_lab and l in b_lab]
    excl_a = [l for l in a_lab if l in out and l not in b_lab]
    excl_b = [l for l in b_lab if l in out and l not in a_lab]
    row = excl_a[-1] if excl_a else None     # matrix rows of the left operand
    col = excl_b[-1] if excl_b else None     # matrix columns of the right operand
    batch = [l for l in out if l in shared + excl_a[:-1] + excl_b[:-1]]
    if len(contracted) > 1 or sorted(out) != sorted(set(batch + excl_a + excl_b)):
        raise SystemExit("unsupported einsum: " + eq)
    a_target = batch + ([row] if row else []) + contracted
    b_target = batch + contracted + ([col] if col else [])
    names = {}
    had_unit_axes = {}
    for tag, in_name, labels, target in (("a", n.input[0], list(a_lab), a_target), ("b", n.input[1], list(b_lab), b_target)):
        perm = [labels.index(l) for l in target if l in labels]
        unsqueeze = [i for i, l in enumerate(target) if l not in labels]
        cur = in_name
        names[tag] = n.output[0] + "_ein_" + tag
        had_unit_axes[tag] = bool(unsqueeze)
        if [labels[i] for i in perm] != labels:
            t = names[tag] + "_t"
            new_nodes.append(helper.make_node("Transpose", [cur], [t], perm=perm, name=n.name + "_ein_t" + tag))
            cur = t
        if unsqueeze:
            new_nodes.append(unsqueeze_node(cur, names[tag], unsqueeze, n.name + "_ein_u" + tag))
        else:
            names[tag] = cur
    mid = n.output[0] + "_ein_m"
    if contracted:
        # A batched MatMul with unit (broadcast) batch axes or more than one
        # batch axis falls to the device's CPU partition, whose kernel crashes.
        # Expand both operands to the full batch shape and use a plain 3-D MatMul.
        dims = dict(zip(a_lab, shapes[n.input[0]]))
        dims.update(dict(zip(b_lab, shapes[n.input[1]])))
        if had_unit_axes["a"] or had_unit_axes["b"] or len(batch) > 1:
            batch_shape = [dims[l] for l in batch]
            for tag, own_labels, target in (("a", a_lab, a_target), ("b", b_lab, b_target)):
                if had_unit_axes[tag]:
                    repeats = [dims[l] if l not in own_labels else 1 for l in batch] + [1] * (len(target) - len(batch))
                    r_name = n.name + "_ein_rep_" + tag
                    new_inits.append(numpy_helper.from_array(np.array(repeats, np.int64), r_name))
            tiled = names[tag] + "_tile"
            new_nodes.append(helper.make_node("Tile", [names[tag], r_name], [tiled], name=n.name + "_ein_tile_" + tag))
            names[tag] = tiled
            # keep the table operand out of the constant pool (see dynamic_one)
            dyn = names["b"] + "_dyn"
            new_nodes.append(helper.make_node("Mul", [names["b"], dynamic_one()], [dyn], name=n.name + "_ein_dyn"))
            names["b"] = dyn
            size = int(np.prod(batch_shape))
            r_dim = dims[row] if row else 1
            c_dim, k_dim = dims[contracted[0]], (dims[col] if col else 1)
            a3, b3 = n.output[0] + "_ein_a3", n.output[0] + "_ein_b3"
            for nm, values in ((a3 + "_shape", [size, r_dim, c_dim]), (b3 + "_shape", [size, c_dim, k_dim]), (mid + "_shape", batch_shape + [r_dim, k_dim])):
                new_inits.append(numpy_helper.from_array(np.array(values, np.int64), nm))
            new_nodes.append(helper.make_node("Reshape", [names["a"], a3 + "_shape"], [a3], name=n.name + "_ein_ra3"))
            new_nodes.append(helper.make_node("Reshape", [names["b"], b3 + "_shape"], [b3], name=n.name + "_ein_rb3"))
            mm = n.output[0] + "_ein_mm3"
            new_nodes.append(helper.make_node("MatMul", [a3, b3], [mm], name=n.name + "_ein_mm"))
            new_nodes.append(helper.make_node("Reshape", [mm, mid + "_shape"], [mid], name=n.name + "_ein_rback"))
        else:
            new_nodes.append(helper.make_node("MatMul", [names["a"], names["b"]], [mid], name=n.name + "_ein_mm"))
    else:
        # outer product: give each operand a unit axis for the other's exclusive label
        a_full, b_full = batch + excl_a + excl_b, batch + excl_a + excl_b
        ta, tb = names["a"] + "_full", names["b"] + "_full"
        new_nodes.append(unsqueeze_node(names["a"], ta, [a_full.index(l) for l in excl_b if l not in a_lab], n.name + "_ein_ua"))
        new_nodes.append(unsqueeze_node(names["b"], tb, [b_full.index(l) for l in excl_a if l not in b_lab], n.name + "_ein_ub"))
        new_nodes.append(helper.make_node("Mul", [ta, tb], [mid], name=n.name + "_ein_mul"))
    result_order = batch + ([row] if row else []) + ([col] if col else [])
    if result_order != list(out):
        new_nodes.append(helper.make_node("Transpose", [mid], [n.output[0]], perm=[result_order.index(l) for l in out], name=n.name + "_ein_to"))
    else:
        # rename: let the last op write the output directly
        new_nodes[-1].output[0] = n.output[0]
    drop.add(n.name)
    stats["Einsum"] += 1
print("einsum equations rewritten:", dict(einsum_eqs))
kept = [n for n in nodes if n.name not in drop]
# topological sort (the simplified graph is not guaranteed to be sorted)
pending = kept + new_nodes
order, produced, placed = [], {i.name for i in list(model.graph.initializer) + new_inits} | {i.name for i in model.graph.input} | set(consts), set()
while pending:
    progress = False
    rest = []
    for n in pending:
        if all((i in produced or i == "") for i in n.input) and n.name not in placed:
            order.append(n)
            produced.update(n.output)
            placed.add(n.name)
            progress = True
        else:
            rest.append(n)
    pending = rest
    if not progress:
        raise SystemExit("cycle or missing producer at: " + ", ".join(n.name for n in pending[:5]))
used = {i for n in order for i in n.input}
graph = helper.make_graph(order, model.graph.name, list(model.graph.input), list(model.graph.output),
                          initializer=[i for i in list(model.graph.initializer) + new_inits if i.name in used])
out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-sam-float")
onnx.checker.check_model(out)
onnx.save(out, dst)
types = collections.Counter(n.op_type for n in order)
print("output nodes", len(order), "LayerNormalization", types["LayerNormalization"], "MatMul", types["MatMul"], "Conv", types["Conv"],
      "quant ops left", sum(v for k, v in types.items() if "equantizeLinear" in k or "Integer" in k))

ort.set_default_logger_severity(3)
ref = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
new = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
x = np.random.default_rng(0).integers(0, 256, size=(1, 3, 1024, 1024)).astype(np.uint8)  # the stock export takes a uint8 image
name = ref.get_inputs()[0].name
refs, outs = ref.run(None, {name: x}), new.run(None, {name: x})
import os  # noqa: E402
os.makedirs(golden, exist_ok=True)
x.tofile(golden + "/input.bin")
for i, (a, b) in enumerate(zip(refs, outs)):
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    print("output %d %s cos vs quantized model %.8f maxdiff %.5f" % (
        i, list(a.shape), float(a64 @ b64 / (np.linalg.norm(a64) * np.linalg.norm(b64))), float(np.abs(a64 - b64).max())))
    b.astype(np.float32).tofile(golden + "/golden_%d.bin" % i)
print("golden (float model) written to", golden)
