"""Rewrite BiRefNet for the X90 NPU with the custom DeformableSample op.

For each of the 20 deformable-attention blocks the whole GatherND sampling
chain (Floor/Cast/Slice/Clip/Transpose/GatherND/Sum) is replaced by one
DeformableSample node taking
    feat = <block>/Pad_output_0        (padded feature, cast to fp16)
    loc  = <block>/Add_output_0        ([1,1,K,2,H,W] float coordinates)
    mod  = <block>/Reshape_18_output_0 (modulator, cast to fp16)
and producing the former Mul_9 output. GlobalAveragePool (imprecise on the
NPU for large spatial sizes) becomes ReduceSum + Mul(1/(H*W)). The dec_att
GAP-branch Resize gets a constant `sizes` input (its Shape/Slice/Concat chain
leaves the output shape symbolic, which breaks inference once the graph is cut
into phases). Dead nodes are then removed.

usage: python birefnet_deform_rewrite.py <src.onnx> <dst.onnx>
"""
import json
import sys
from collections import Counter

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
model = onnx.load(src)
orig_model_for_shapes = onnx.ModelProto()
orig_model_for_shapes.CopyFrom(model)
graph = model.graph


etype_of = {}


def infer_shapes(m):
    inferred = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
    shapes = {}
    for vi in list(inferred.graph.value_info) + list(inferred.graph.output) + list(inferred.graph.input):
        etype_of[vi.name] = vi.type.tensor_type.elem_type
        dims = []
        for axis, d in enumerate(vi.type.tensor_type.shape.dim):
            if d.HasField("dim_value"):
                dims.append(d.dim_value)
            elif axis == 0:
                dims.append(1)  # the export has a fixed batch of 1
            else:
                dims.append(None)  # symbolic
        shapes[vi.name] = dims
    return shapes


shape_of = infer_shapes(model)

gap_axes = numpy_helper.from_array(np.asarray([2, 3], dtype=np.int64), "lightraw_gap_axes")
graph.initializer.append(gap_axes)

orig_producer = {o: n for n in graph.node for o in n.output}
orig_inits = {t.name: t for t in graph.initializer}


def const_array(name):
    """Numpy value of a Constant node output or an initializer."""
    if name in orig_inits:
        return numpy_helper.to_array(orig_inits[name])
    value = helper.get_attribute_value(orig_producer[name].attribute[0])
    return numpy_helper.to_array(value) if isinstance(value, TensorProto) else np.asarray(value)


# Per block everything stays 4-D. The original 6-D loc/mod/out tensors are
# contiguous views of [1,2K,H,W] / [1,K,H,W] / [1,C*K,H,W], and the
# pixel-shuffle + r x r strided conv after the kernel equals a 1x1 conv on the
# kernel output with the weight reshaped [256, C, r, r] -> [256, C*r*r, 1, 1].
block_new = {}
block_drop = set()
block_drop_prefixes = []
replaced_blocks = 0
for node in graph.node:
    is_deform_out = (
        node.op_type == "Mul"
        and node.name.endswith("/Mul_9")
        and node.input[0].endswith("/Sum_output_0")
        and node.input[1].endswith("/Reshape_18_output_0")
    )
    if not is_deform_out:
        continue
    p = node.name[: -len("Mul_9")]
    conv = orig_producer[p + "Conv_output_0"]
    block_drop_prefixes.append(p)
    wshape = list(orig_inits[conv.input[1]].dims)
    loc_shape = shape_of[p + "Add_output_0"]
    k, h, w = int(loc_shape[2]), int(loc_shape[4]), int(loc_shape[5])
    if len(wshape) != 4 or wshape[2] * wshape[3] != k or wshape[1] != shape_of[p + "Pad_output_0"][1]:
        raise SystemExit(f"unexpected regular_conv weight {wshape} for K={k} in {p}")
    grid4d_name = p + "grid4d"
    graph.initializer.append(numpy_helper.from_array(const_array(p + "Constant_2_output_0").reshape(1, 2 * k, h, w), grid4d_name))
    folded_name = p + "folded_conv.weight"
    graph.initializer.append(numpy_helper.from_array(const_array(conv.input[1]).reshape(wshape[0], wshape[1] * k, 1, 1), folded_name))
    block_drop |= {node.name, p + "Reshape", p + "Add", p + "Reshape_18", p + "Reshape_19", p + "Transpose_8", p + "Reshape_20", conv.name}
    block_new[p + "Reshape"] = [
        helper.make_node("Add", [p + "offset_conv/Conv_output_0", grid4d_name], [p + "Add4d_output_0"], name=p + "Add4d"),
    ]
    block_new[conv.name] = [
        helper.make_node("Cast", [p + "Pad_output_0"], [p + "ds_feat_f16"], name=p + "ds_feat_cast", to=TensorProto.FLOAT16),
        helper.make_node("Cast", [p + "Mul_output_0"], [p + "ds_mod_f16"], name=p + "ds_mod_cast", to=TensorProto.FLOAT16),
        helper.make_node("DeformableSample", [p + "ds_feat_f16", p + "Add4d_output_0", p + "ds_mod_f16"], [p + "ds_out_f16"], name=p + "DeformableSample"),
        helper.make_node("Cast", [p + "ds_out_f16"], [p + "ds_out_f32"], name=p + "ds_out_cast", to=TensorProto.FLOAT),
        helper.make_node("Conv", [p + "ds_out_f32", folded_name], list(conv.output), name=p + "folded_conv"),
    ]
    replaced_blocks += 1

new_nodes = []
replaced_gaps = 0
for node in graph.node:
    if node.name in block_new:
        new_nodes += block_new[node.name]
    elif node.name in block_drop:
        continue
    elif node.op_type == "GlobalAveragePool":
        x, out = node.input[0], node.output[0]
        shape = shape_of.get(x)
        if not shape or len(shape) != 4 or shape[2] <= 0 or shape[3] <= 0:
            raise SystemExit(f"GlobalAveragePool input shape unknown for {node.name}: {shape}")
        scale = numpy_helper.from_array(
            np.asarray(1.0 / (shape[2] * shape[3]), dtype=np.float32), node.name + "_inv"
        )
        graph.initializer.append(scale)
        new_nodes += [
            helper.make_node("ReduceSum", [x, gap_axes.name], [out + "_sum"], name=node.name + "_reducesum", keepdims=1),
            helper.make_node("Mul", [out + "_sum", scale.name], [out], name=node.name + "_scale"),
        ]
        replaced_gaps += 1
    else:
        new_nodes.append(node)

# Static `sizes` for every Resize. Each sizes input is a short chain over
# Shape/Gather/Slice/Concat/... of statically shaped tensors, so it folds to a
# constant; folding one Resize lets ONNX infer its output statically, which
# unlocks the next ones.
FOLD_OPS = {"Constant", "Shape", "Gather", "Slice", "Concat", "Unsqueeze", "Squeeze", "Cast", "Mul", "Div", "Add", "Sub"}
ONNX_DTYPE = {TensorProto.INT64: np.int64, TensorProto.INT32: np.int32, TensorProto.FLOAT: np.float32,
              TensorProto.FLOAT16: np.float16, TensorProto.BOOL: bool, TensorProto.DOUBLE: np.float64}


def fold_resize_sizes(nodes, inits):
    """Replace dynamic Resize `sizes` inputs with constants where the chain folds."""
    producer = {o: n for n in nodes for o in n.output}
    cache = {}

    def evaluate(name, depth=0):
        if name in inits:
            return numpy_helper.to_array(inits[name])
        if name in cache:
            return cache[name]
        node = producer.get(name)
        if node is None or node.op_type not in FOLD_OPS or depth > 32:
            return None
        ins = list(node.input)

        def arg(i):
            return evaluate(ins[i], depth + 1) if i < len(ins) and ins[i] else None

        op, attrs = node.op_type, {a.name: helper.get_attribute_value(a) for a in node.attribute}
        val = None
        if op == "Constant":
            val = helper.get_attribute_value(node.attribute[0])
            if isinstance(val, TensorProto):
                val = numpy_helper.to_array(val)
            else:
                val = np.asarray(val)
        elif op == "Shape":
            shp = shape_of.get(ins[0])
            val = None if shp is None or any(d is None for d in shp) else np.asarray(shp, dtype=np.int64)
        elif op == "Gather":
            data, idx = arg(0), arg(1)
            if data is not None and idx is not None:
                val = np.take(data, idx, axis=attrs.get("axis", 0))
        elif op == "Slice":
            data, starts, ends = arg(0), arg(1), arg(2)
            axes, steps = arg(3), arg(4)
            if data is not None and starts is not None and ends is not None:
                axes = axes if axes is not None else np.arange(len(starts))
                steps = steps if steps is not None else np.ones_like(starts)
                sl = [slice(None)] * data.ndim
                for a, s, e, st in zip(axes, starts, ends, steps):
                    a = int(a) % data.ndim
                    s, e = int(s), int(e)
                    if s < 0:
                        s += data.shape[a]
                    if e < 0:
                        e += data.shape[a]
                    sl[a] = slice(s, e, int(st))
                val = data[tuple(sl)]
        elif op == "Concat":
            parts = [evaluate(i, depth + 1) for i in ins if i]
            if all(p is not None for p in parts):
                val = np.concatenate(parts, axis=attrs.get("axis", 0))
        elif op in ("Unsqueeze", "Squeeze"):
            data, axes = arg(0), arg(1)
            if data is not None and axes is not None:
                axes = [int(a) for a in np.atleast_1d(axes)]
                if op == "Unsqueeze":
                    for a in sorted(axes):
                        data = np.expand_dims(data, a)
                else:
                    data = np.squeeze(data, axis=tuple(axes))
                val = data
        elif op == "Cast":
            data = arg(0)
            if data is not None:
                val = data.astype(ONNX_DTYPE[attrs["to"]])
        elif op in ("Mul", "Div", "Add", "Sub"):
            a, b = arg(0), arg(1)
            if a is not None and b is not None:
                if op == "Mul":
                    val = a * b
                elif op == "Div":
                    val = (a // b) if np.issubdtype(a.dtype, np.integer) else a / b
                elif op == "Add":
                    val = a + b
                else:
                    val = a - b
        cache[name] = val
        return val

    fixed = []
    for idx, node in enumerate(nodes):
        if node.op_type != "Resize":
            continue
        sizes_name = node.input[3] if len(node.input) > 3 else ""
        if sizes_name.endswith("_sizes_const"):
            continue
        sizes = evaluate(sizes_name) if sizes_name else None
        if sizes is None:
            continue
        const_name = node.name + "_sizes_const"
        inits[const_name] = numpy_helper.from_array(np.asarray(sizes, dtype=np.int64), const_name)
        nodes[idx] = helper.make_node("Resize", [node.input[0], "", "", const_name], list(node.output), name=node.name, **{
            a.name: helper.get_attribute_value(a) for a in node.attribute})
        fixed.append(node.name)
    return fixed


fixed_resizes = 0
inits_by_name = {t.name: t for t in graph.initializer}


def ort_shapes(m, wanted):
    """Real static shapes of `wanted` tensors, read from one host ORT run of the
    original graph (the backbone's Shape-driven Reshapes defeat ONNX inference)."""
    import onnxruntime as ort

    probe = onnx.ModelProto()
    probe.CopyFrom(m)
    known = {o.name for o in probe.graph.output}
    for name in wanted:
        if name not in known:
            probe.graph.output.append(helper.make_empty_tensor_value_info(name))
    sess = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.zeros([d for d in shape_of[probe.graph.input[0].name]], dtype=np.float32)
    outs = sess.run(sorted(wanted), {probe.graph.input[0].name: x})
    return {w: list(o.shape) for w, o in zip(sorted(wanted), outs)}


def shape_inputs_of_dynamic_resizes(nodes):
    """Tensors whose Shape feeds a still-dynamic Resize `sizes` chain."""
    producer = {o: n for n in nodes for o in n.output}
    wanted = set()

    def walk(name, depth=0):
        n = producer.get(name)
        if n is None or depth > 32:
            return
        if n.op_type == "Shape":
            wanted.add(n.input[0])
            return
        for i in n.input:
            if i:
                walk(i, depth + 1)

    for n in nodes:
        if n.op_type == "Resize" and not (len(n.input) > 3 and n.input[3].endswith("_sizes_const")):
            walk(n.input[3])
    return wanted


ort_filled = 0
for _ in range(10):
    fixed = fold_resize_sizes(new_nodes, inits_by_name)
    fixed_resizes += len(fixed)
    if not fixed:
        wanted = shape_inputs_of_dynamic_resizes(new_nodes)
        missing = {w for w in wanted if w in shape_of and any(d is None for d in shape_of[w]) or w not in shape_of}
        if not missing:
            break
        for name, shp in ort_shapes(model, missing).items():
            shape_of[name] = shp
            ort_filled += 1
        continue


# Real shapes of the kernel interface tensors (stages 1-4 carry a symbolic batch
# dim that defeats ONNX inference downstream), taken from the same host ORT run
# on the original graph and persisted next to the model for the chain splitter.
interface = {}
wanted = set()
for p in block_drop_prefixes:
    wanted |= {p + "Pad_output_0", p + "Add_output_0", p + "Mul_output_0"}
for name, shp in ort_shapes(model, wanted).items():
    interface[name] = shp
with open(dst + ".shapes.json", "w") as f:
    json.dump(interface, f)
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    del probe.graph.node[:]
    probe.graph.node.extend(new_nodes)
    del probe.graph.initializer[:]
    probe.graph.initializer.extend(inits_by_name.values())
    shape_of = infer_shapes(probe)
del graph.initializer[:]
graph.initializer.extend(inits_by_name.values())

# Dead-code elimination: keep only nodes reachable from the graph outputs.
producer = {}
for node in new_nodes:
    for o in node.output:
        producer[o] = node
needed = set()
stack = [o.name for o in graph.output]
while stack:
    t = stack.pop()
    if t in needed:
        continue
    needed.add(t)
    node = producer.get(t)
    if node is not None:
        stack.extend(i for i in node.input if i)
keep = [n for n in new_nodes if any(o in needed for o in n.output)]
init_names = {i.name for i in graph.initializer}
used_inits = {i for n in keep for i in n.input if i in init_names}
inits = [i for i in graph.initializer if i.name in used_inits]

del graph.node[:]
graph.node.extend(keep)
del graph.initializer[:]
graph.initializer.extend(inits)
del graph.value_info[:]
final = onnx.shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
value_info = [vi for vi in final.graph.value_info if vi.name in needed]
graph.value_info.extend(value_info)

# Constant folding with host ORT: every node whose inputs are all initializers
# or outputs of other constant nodes (Swin relative-position index chains,
# Shape-driven masks, Expand of constant biases ...) is evaluated once and
# replaced by initializers. This removes Mod/Expand/BroadcastTo nodes that the
# X90 OMG pre-check rejects and shrinks the backbone phase.
# Static shapes: every Shape whose input shape is fully known becomes an
# initializer, which turns the index/mask chains that consume it into constants.
shape_of = infer_shapes(model)
init_names = {t.name for t in graph.initializer}
static_shape_nodes = set()
for n in graph.node:
    if n.op_type == "Shape" and n.input[0] in shape_of and all(d is not None for d in shape_of[n.input[0]]):
        graph.initializer.append(numpy_helper.from_array(np.asarray(shape_of[n.input[0]], dtype=np.int64), n.output[0]))
        static_shape_nodes.add(n.name)
keep_nodes = [n for n in graph.node if n.name not in static_shape_nodes]
del graph.node[:]
graph.node.extend(keep_nodes)

producer = {o: n for n in graph.node for o in n.output}
const_nodes = set()
init_names = {t.name for t in graph.initializer}
const_outputs = set()
changed = True
while changed:
    changed = False
    for n in graph.node:
        if n.name in const_nodes:
            continue
        if all((not i) or i in init_names or i in const_outputs for i in n.input):
            const_nodes.add(n.name)
            const_outputs.update(n.output)
            changed = True
non_const_inputs = set()
for n in graph.node:
    if n.name not in const_nodes:
        non_const_inputs.update(i for i in n.input if i)
fold_targets = [o for o in sorted(const_outputs) if o in non_const_inputs or o in {x.name for x in graph.output}]
if fold_targets:
    sub = helper.make_graph([n for n in graph.node if n.name in const_nodes], "const_fold",
                            [], [helper.make_empty_tensor_value_info(o) for o in fold_targets],
                            initializer=[t for t in graph.initializer if t.name in {i for n in graph.node if n.name in const_nodes for i in n.input}])
    sub_model = helper.make_model(sub, opset_imports=list(model.opset_import), producer_name="lightraw-const-fold")
    sub_model.ir_version = model.ir_version
    import onnxruntime as ort
    sess = ort.InferenceSession(sub_model.SerializeToString(), providers=["CPUExecutionProvider"])
    values = sess.run(fold_targets, {})
    for name, val in zip(fold_targets, values):
        graph.initializer.append(numpy_helper.from_array(np.asarray(val), name))
    keep_nodes = [n for n in graph.node if n.name not in const_nodes]
    init_names = {t.name for t in graph.initializer}
    used = {i for n in keep_nodes for i in n.input if i in init_names} | {x.name for x in graph.output}
    keep_inits = [t for t in graph.initializer if t.name in used]
    del graph.node[:]
    graph.node.extend(keep_nodes)
    del graph.initializer[:]
    graph.initializer.extend(keep_inits)
# Declare static shapes for every tensor ONNX inference left symbolic (the
# backbone's Shape-driven Reshapes): OMG refuses rank-changing Reshapes whose
# source shape is dynamic. One host ORT run on the original graph measures them.
shape_of = infer_shapes(model)
orig_outputs = {o for n in orig_producer.values() for o in n.output} | {i.name for i in model.graph.input}
symbolic = sorted(t for t, d in shape_of.items() if any(x is None for x in d) and t in orig_outputs and t not in {x.name for x in graph.output})
if symbolic:
    measured = ort_shapes(orig_model_for_shapes, set(symbolic))
    del graph.value_info[:]
    graph.value_info.extend(v for v in value_info if v.name not in measured)
    for name, dims in measured.items():
        graph.value_info.append(helper.make_tensor_value_info(name, etype_of.get(name, TensorProto.FLOAT), dims))
print(f"declared static shapes for {len(symbolic)} tensors")

onnx.save(model, dst)
ops = Counter(n.op_type for n in graph.node)
remaining_dyn = sum(1 for n in new_nodes if n.op_type == "Resize" and not (len(n.input) > 3 and n.input[3].endswith("_sizes_const")))
print(f"blocks replaced {replaced_blocks}, GlobalAveragePool replaced {replaced_gaps}, static Resize sizes {fixed_resizes}, "
      f"dynamic left {remaining_dyn}, ORT-filled shapes {ort_filled}")
print(f"nodes {len(keep)} (from {len(new_nodes) + 0}), initializers {len(inits)}")
print("remaining GatherND", ops.get("GatherND", 0), "GlobalAveragePool", ops.get("GlobalAveragePool", 0),
      "DeformableSample", ops.get("DeformableSample", 0))
print(dst)
