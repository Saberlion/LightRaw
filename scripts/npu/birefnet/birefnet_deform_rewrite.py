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
import os
import sys
from collections import Counter

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
host_input = sys.argv[3] if len(sys.argv) > 3 else ""  # optional f32 input for the host rewrite check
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


# One host ORT run on the original graph measures every tensor ONNX inference
# leaves symbolic (the backbone's Shape-driven Reshapes) plus the kernel
# interface tensors (stages 1-4 carry a symbolic batch dim downstream).
probe = onnx.ModelProto()
probe.CopyFrom(model)
del probe.graph.node[:]
probe.graph.node.extend(new_nodes)
del probe.graph.initializer[:]
probe.graph.initializer.extend(inits_by_name.values())
for k, v in infer_shapes(probe).items():
    if (v and not any(d is None for d in v)) or k not in shape_of:
        shape_of[k] = v
orig_outputs = {o for n in orig_producer.values() for o in n.output}
symbolic = sorted(t for t, d in shape_of.items() if any(x is None for x in d) and t in orig_outputs)
interface_wanted = {p + s for p in block_drop_prefixes for s in ("Pad_output_0", "Add_output_0", "Mul_output_0")}
measured = ort_shapes(orig_model_for_shapes, set(symbolic) | interface_wanted) if (symbolic or interface_wanted) else {}
shape_of.update(measured)
with open(dst + ".shapes.json", "w") as f:
    json.dump({n: measured[n] for n in interface_wanted if n in measured}, f)
del graph.initializer[:]
graph.initializer.extend(inits_by_name.values())


def add_init(array, name):
    inits_by_name[name] = numpy_helper.from_array(np.asarray(array), name)
    return name


def static(t):
    s = shape_of.get(t)
    return s if s and all(d is not None for d in s) else None


# Swin backbone in 4-D. OMG rejects Reshapes/Transposes above rank 4 on X90.
#  (1) window partition  [1,H,W,C] -> [1,nW,7,nW,7,C] -> perm(0,1,3,2,4,5) -> [nW*nW,7,7,C]
#      = Reshape [nW,7,nW,7C] -> Transpose(0,2,1,3) -> [nW,nW,7,7C]; (kx,c) stay merged,
#      so the token order (wy,wx,ky,kx,c) is exactly the original one.
#  (2) window reverse    = the same two ops with the roles of (ky) and (wx) swapped.
#  (3) qkv split         [N,49,3,h,d] -> perm(2,0,3,1,4) -> Gather(axis 0)
#      = channel Slice + Reshape [N,49,h,d] + Transpose(0,2,1,3) per q/k/v.
#  (4) shifted mask add  [N,3,49,49] -> [1,N,3,49,49] + mask[1,N,1,49,49] -> back
#      = Add with the mask reshaped [N,1,49,49] (4-D broadcast).
drop_nodes = set()
replacements = {}
flatten_counts = Counter()
producer = {o: n for n in new_nodes for o in n.output}
consumers = {}
for n in new_nodes:
    for i in n.input:
        consumers.setdefault(i, []).append(n)
for n in new_nodes:
    perm = next((helper.get_attribute_value(a) for a in n.attribute if a.name == "perm"), None)
    if n.op_type == "Transpose" and perm == [0, 1, 3, 2, 4, 5]:
        r = producer.get(n.input[0])
        rs = static(n.input[0])
        if r is None or r.op_type != "Reshape" or not rs or len(rs) != 6 or rs[0] != 1:
            continue
        if rs[2] == rs[4] and rs[1] == rs[3]:          # (1) partition: [1,nW,7,nW,7,C]
            n_w, win, c = rs[1], rs[2], rs[5]
            grid = [n_w, win, n_w, win * c]            # (wy, ky, wx, (kx c)) -> perm -> (wy, wx, ky, kc)
        elif rs[3] == rs[4] and rs[1] == rs[2]:        # (2) reverse: [1,nW,nW,7,7,C]
            n_w, win, c = rs[1], rs[3], rs[5]
            grid = [n_w, n_w, win, win * c]            # (wy, wx, ky, (kx c)) -> perm -> (wy, ky, wx, kc)
        else:
            continue
        shape_init = add_init(grid, r.name + "_4d_shape")
        replacements[r.name] = [helper.make_node("Reshape", [r.input[0], shape_init], list(r.output), name=r.name)]
        replacements[n.name] = [helper.make_node("Transpose", list(r.output), list(n.output), name=n.name, perm=[0, 2, 1, 3])]
        flatten_counts["window_partition" if rs[2] == rs[4] else "window_reverse"] += 1
    elif n.op_type == "Transpose" and perm == [2, 0, 3, 1, 4]:
        r = producer.get(n.input[0])
        rs = static(n.input[0])
        gathers = [c for c in consumers.get(n.output[0], []) if c.op_type == "Gather" and c.input[0] == n.output[0]]
        if r is None or r.op_type != "Reshape" or not rs or len(rs) != 5 or rs[2] != 3 or not gathers:
            continue
        x = r.input[0]
        n_win, n_tok, heads, dim = rs[0], rs[1], rs[3], rs[4]
        chunk = heads * dim
        reps = []
        for g in gathers:
            try:
                idx = int(const_array(g.input[1]))
            except (KeyError, TypeError, ValueError):
                idx = None
            if idx is None or idx not in (0, 1, 2):
                reps = []
                break
            s_name = add_init([idx * chunk], g.name + "_start")
            e_name = add_init([(idx + 1) * chunk], g.name + "_end")
            ax_name = add_init([2], g.name + "_axis")
            sh_name = add_init([n_win, n_tok, heads, dim], g.name + "_4d_shape")
            reps += [
                helper.make_node("Slice", [x, s_name, e_name, ax_name], [g.name + "_sliced"], name=g.name + "_slice"),
                helper.make_node("Reshape", [g.name + "_sliced", sh_name], [g.name + "_reshaped"], name=g.name + "_reshape"),
                helper.make_node("Transpose", [g.name + "_reshaped"], list(g.output), name=g.name, perm=[0, 2, 1, 3]),
            ]
        if reps:
            replacements[r.name] = []
            replacements[n.name] = reps
            for g in gathers:
                drop_nodes.add(g.name)
            flatten_counts["qkv_split"] += 1
if replacements:
    new_nodes = [rep for n in new_nodes for rep in (replacements[n.name] if n.name in replacements else ([] if n.name in drop_nodes else [n]))]
del graph.initializer[:]
graph.initializer.extend(inits_by_name.values())
print("backbone 4-D flatten:", dict(flatten_counts))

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
def static_shapes():
    """Every Shape whose input shape is known becomes an initializer."""
    for _i in graph.input:
        measured.setdefault(_i.name, shape_of[_i.name])
    for _t, _d in infer_shapes(model).items():
        if _t in measured:
            continue  # ORT-measured shapes win over ONNX inference
        if (_d and not any(_x is None for _x in _d)) or _t not in shape_of:
            shape_of[_t] = _d
    static_shape_nodes = set()
    shape_inputs = {n.input[0] for n in graph.node if n.op_type == "Shape"}
    to_measure = sorted(t for t in shape_inputs if t not in measured and t in orig_outputs)
    if to_measure:
        measured.update(ort_shapes(orig_model_for_shapes, to_measure))
        shape_of.update(measured)
    for n in graph.node:
        if n.op_type == "Shape" and n.input[0] in measured:
            graph.initializer.append(numpy_helper.from_array(np.asarray(measured[n.input[0]], dtype=np.int64), n.output[0]))
            static_shape_nodes.add(n.name)
    keep_nodes = [n for n in graph.node if n.name not in static_shape_nodes]
    del graph.node[:]
    graph.node.extend(keep_nodes)


def const_fold():
    """Evaluate every node whose inputs are all constants with host ORT and
    replace it by initializers (Swin index/mask chains, Shape-driven sizes)."""
    import onnxruntime as ort
    const_nodes, const_outputs = set(), set()
    init_names = {t.name for t in graph.initializer}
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
    if not fold_targets:
        return 0
    sub = helper.make_graph([n for n in graph.node if n.name in const_nodes], "const_fold",
                            [], [helper.make_empty_tensor_value_info(o) for o in fold_targets],
                            initializer=[t for t in graph.initializer if t.name in {i for n in graph.node if n.name in const_nodes for i in n.input}])
    sub_model = helper.make_model(sub, opset_imports=list(model.opset_import), producer_name="lightraw-const-fold")
    sub_model.ir_version = model.ir_version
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
    return len(const_nodes)


static_shapes()
const_fold()
# (4) shifted-window mask add, now that const folding has materialised the mask:
# [N,3,L,L] -> Reshape [1,N,3,L,L] -> Add(mask[1,N,1,L,L]) -> Reshape [N,3,L,L]
# becomes one 4-D Add with the mask reshaped [N,1,L,L] (broadcast over heads).
init_by_name = {t.name: t for t in graph.initializer}
producer = {o: n for n in graph.node for o in n.output}
consumers = {}
for n in graph.node:
    for i in n.input:
        consumers.setdefault(i, []).append(n)
mask_adds = []
for n in graph.node:
    if n.op_type != "Add" or len(n.input) != 2 or n.input[1] not in init_by_name:
        continue
    mask = numpy_helper.to_array(init_by_name[n.input[1]])
    r = producer.get(n.input[0])
    back = [c for c in consumers.get(n.output[0], []) if c.op_type == "Reshape"]
    if mask.ndim == 5 and mask.shape[0] == 1 and mask.shape[2] == 1 and r is not None and r.op_type == "Reshape" and len(back) == 1:
        mask_adds.append((n, r, back[0], mask))
if mask_adds:
    rebuilt, drop_names = [], set()
    for n, r, b, mask in mask_adds:
        mask4 = numpy_helper.from_array(mask.reshape(mask.shape[1], 1, mask.shape[3], mask.shape[4]), n.name + "_mask4d")
        graph.initializer.append(mask4)
        rebuilt.append(helper.make_node("Add", [r.input[0], mask4.name], list(b.output), name=n.name))
        drop_names.update({r.name, b.name})
        flatten_counts["shifted_mask_add"] += 1
    replaced_names = {m[0].name for m in mask_adds}
    keep_nodes = [n for n in graph.node if n.name not in drop_names and n.name not in replaced_names]
    del graph.node[:]
    graph.node.extend(keep_nodes + rebuilt)
    print("backbone 4-D flatten (post-fold):", dict(flatten_counts))
# Final static shapes and host validation of the rewrite. ORT cannot run the
# custom op, so every DeformableSample is replaced by a shape-equivalent stub
# (Expand of `mod`); one ORT run of the stubbed rewritten graph then measures
# every tensor ONNX inference still leaves symbolic, and its output is compared
# with the original model on the same input to prove the rewrites are faithful.
import onnxruntime as ort



def deform_sample_stub(p, feat, loc, mod, out, c, hp, wp, h, w, k):
    """Standard-ONNX equivalent of the 4-D DeformableSample (host ORT cannot run
    the custom op): clamp-then-floor bilinear sampling via Gather(axis=1) on the
    flattened feature, with the kernel's memory layout (out channel = c*K + k).
    Used only to validate the rewrite numerically; never compiled for the NPU."""
    nodes, inits = [], []
    n = [0]

    def nm(s):
        n[0] += 1
        return f"{p}stub{n[0]:05d}_{s}"

    def const(v, dtype):
        name = nm("c")
        inits.append(numpy_helper.from_array(np.asarray(v, dtype=dtype), name))
        return name

    feat32, mod32 = nm("feat32"), nm("mod32")
    nodes.append(helper.make_node("Cast", [feat], [feat32], name=nm("cast_feat"), to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Cast", [mod], [mod32], name=nm("cast_mod"), to=TensorProto.FLOAT))
    feat_flat = nm("feat_flat")
    nodes.append(helper.make_node("Reshape", [feat32, const([c, hp * wp], np.int64)], [feat_flat], name=nm("feat_flat")))
    per_k = []
    for kk in range(k):
        y = nm("y")
        x = nm("x")
        nodes.append(helper.make_node("Slice", [loc, const([2 * kk], np.int64), const([2 * kk + 1], np.int64), const([1], np.int64)], [y], name=nm("slice_y")))
        nodes.append(helper.make_node("Slice", [loc, const([2 * kk + 1], np.int64), const([2 * kk + 2], np.int64), const([1], np.int64)], [x], name=nm("slice_x")))
        mk = nm("mk")
        nodes.append(helper.make_node("Slice", [mod32, const([kk], np.int64), const([kk + 1], np.int64), const([1], np.int64)], [mk], name=nm("slice_m")))
        # clamp to [0, size-1] (kernel semantics), then floor
        yc, xc = nm("yc"), nm("xc")
        nodes.append(helper.make_node("Clip", [y, const(0.0, np.float32), const(float(wp - 1), np.float32)], [yc], name=nm("clip_y")))
        nodes.append(helper.make_node("Clip", [x, const(0.0, np.float32), const(float(wp - 1), np.float32)], [xc], name=nm("clip_x")))
        y0f, x0f, y0i, x0i = nm("y0f"), nm("x0f"), nm("y0i"), nm("x0i")
        nodes += [
            helper.make_node("Floor", [yc], [y0f], name=nm("floor_y")),
            helper.make_node("Floor", [xc], [x0f], name=nm("floor_x")),
            helper.make_node("Cast", [y0f], [y0i], name=nm("cast_y0"), to=TensorProto.INT32),
            helper.make_node("Cast", [x0f], [x0i], name=nm("cast_x0"), to=TensorProto.INT32),
        ]
        y1i, x1i = nm("y1i"), nm("x1i")
        y1raw, x1raw = nm("y1raw"), nm("x1raw")
        nodes += [
            helper.make_node("Add", [y0i, const(1, np.int32)], [y1raw], name=nm("add_y1")),
            helper.make_node("Clip", [y1raw, const(0, np.int32), const(int(wp - 1), np.int32)], [y1i], name=nm("clip_y1")),
            helper.make_node("Add", [x0i, const(1, np.int32)], [x1raw], name=nm("add_x1")),
            helper.make_node("Clip", [x1raw, const(0, np.int32), const(int(wp - 1), np.int32)], [x1i], name=nm("clip_x1")),
        ]
        dx, dy = nm("dx"), nm("dy")
        nodes += [
            helper.make_node("Sub", [xc, x0f], [dx], name=nm("dx")),
            helper.make_node("Sub", [yc, y0f], [dy], name=nm("dy")),
        ]
        one = const(1.0, np.float32)
        wp_const = const(int(wp), np.int32)
        samples = []
        for tag, yy, xx, use_dx, use_dy in (("00", y0i, x0i, False, False), ("01", y0i, x1i, True, False),
                                            ("10", y1i, x0i, False, True), ("11", y1i, x1i, True, True)):
            idx = nm("idx" + tag)
            ymul = nm("ymul" + tag)
            nodes.append(helper.make_node("Mul", [yy, wp_const], [ymul], name=ymul))
            nodes.append(helper.make_node("Add", [ymul, xx], [idx], name=nm("idx" + tag)))
            g = nm("g" + tag)
            nodes.append(helper.make_node("Gather", [feat_flat, idx], [g], name=nm("gather" + tag), axis=1))
            wgt = nm("w" + tag)
            if use_dx:
                a = dx
            else:
                a = nm("onex" + tag)
                nodes.append(helper.make_node("Sub", [one, dx], [a], name=a))
            if use_dy:
                b = dy
            else:
                b = nm("oney" + tag)
                nodes.append(helper.make_node("Sub", [one, dy], [b], name=b))
            nodes.append(helper.make_node("Mul", [a, b], [wgt], name=nm("mulw" + tag)))
            s = nm("s" + tag)
            nodes.append(helper.make_node("Mul", [g, wgt], [s], name=nm("mulg" + tag)))
            samples.append(s)
        sum01, sum23, total = nm("sum01"), nm("sum23"), nm("sum")
        nodes += [
            helper.make_node("Add", [samples[0], samples[1]], [sum01], name=nm("sum01")),
            helper.make_node("Add", [samples[2], samples[3]], [sum23], name=nm("sum23")),
            helper.make_node("Add", [sum01, sum23], [total], name=nm("sum")),
            helper.make_node("Mul", [total, mk], [nm("outk")], name=nm("outk")),
        ]
        per_k.append(nodes[-1].output[0])
        nodes.append(helper.make_node("Unsqueeze", [nodes[-1].output[0], const([2], np.int64)], [nm("outk_u")], name=nm("outk_u")))
        per_k[-1] = nodes[-1].output[0]
    cat = nm("cat")
    nodes.append(helper.make_node("Concat", per_k, [cat], name=nm("cat"), axis=2))
    out32 = nm("out32")
    nodes.append(helper.make_node("Reshape", [cat, const([1, c * k, h, w], np.int64)], [out32], name=nm("reshape_out")))
    nodes.append(helper.make_node("Cast", [out32], [out], name=nm("cast_out"), to=TensorProto.FLOAT16))
    return nodes, inits


def build_stub():
    """The rewritten graph with every DeformableSample replaced by its
    standard-ONNX equivalent, so host ORT can run it."""
    stub_nodes, stub_inits = [], []
    for n in graph.node:
        if n.op_type != "DeformableSample":
            stub_nodes.append(n)
            continue
        p = n.name[: -len("DeformableSample")]
        fs, ms = shape_of[p + "Pad_output_0"], shape_of[p + "Mul_output_0"]
        s_nodes, s_inits = deform_sample_stub(p, n.input[0], n.input[1], n.input[2], n.output[0],
                                              fs[1], fs[2], fs[3], ms[2], ms[3], ms[1])
        stub_nodes += s_nodes
        stub_inits += s_inits
    stub_graph = helper.make_graph(stub_nodes, "stub", list(graph.input), list(graph.output),
                                   initializer=list(graph.initializer) + stub_inits)
    stub_model = helper.make_model(stub_graph, opset_imports=list(model.opset_import), producer_name="lightraw-stub")
    stub_model.ir_version = model.ir_version
    return stub_model


def with_outputs(m, names):
    m2 = onnx.ModelProto()
    m2.CopyFrom(m)
    for name in names:
        m2.graph.output.append(helper.make_empty_tensor_value_info(name))
    return m2


def ort_plain(m):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(m.SerializeToString(), opt, providers=["CPUExecutionProvider"])


# Round 2: measure the Shape inputs this rewrite itself created on the stubbed
# graph, re-run static Shapes / const folding, then remove the two operator
# types X90 OMG still rejects: identity Resizes and Split (no SplitV).
todo = sorted({n.input[0] for n in graph.node if n.op_type == "Shape"} - set(measured))
if todo:
    s1 = ort_plain(with_outputs(build_stub(), todo))
    x0 = np.zeros(shape_of[graph.input[0].name], dtype=np.float32)
    measured.update(zip(todo, [list(v.shape) for v in s1.run(todo, {graph.input[0].name: x0})]))
    shape_of.update(measured)
static_shapes()
const_fold()
id_resizes = 0
keep_nodes = []
for n in graph.node:
    if n.op_type == "Resize" and n.input[3] in {t.name for t in graph.initializer}:
        init = next(t for t in graph.initializer if t.name == n.input[3])
        if list(numpy_helper.to_array(init)) == measured.get(n.input[0]) or list(numpy_helper.to_array(init)) == shape_of.get(n.input[0]):
            keep_nodes.append(helper.make_node("Identity", [n.input[0]], list(n.output), name=n.name))
            id_resizes += 1
            continue
    keep_nodes.append(n)
del graph.node[:]
graph.node.extend(keep_nodes)
splits = 0
keep_nodes = []
init_by_name = {t.name: t for t in graph.initializer}
for n in graph.node:
    if n.op_type != "Split":
        keep_nodes.append(n)
        continue
    axis = next((helper.get_attribute_value(a) for a in n.attribute if a.name == "axis"), 0)
    shp = measured.get(n.input[0]) or shape_of.get(n.input[0])
    if shp is None:
        keep_nodes.append(n)
        continue
    axis %= len(shp)
    sizes = list(numpy_helper.to_array(init_by_name[n.input[1]])) if len(n.input) > 1 else None
    if sizes is None:
        sizes = [shp[axis] // len(n.output)] * len(n.output)
    start = 0
    for i, (out, sz) in enumerate(zip(n.output, sizes)):
        keep_nodes.append(helper.make_node("Slice", [n.input[0], add_init([start], n.name + f"_s{i}"), add_init([start + int(sz)], n.name + f"_e{i}"),
                                                      add_init([axis], n.name + f"_a{i}")], [out], name=n.name + f"_slice{i}"))
        start += int(sz)
    splits += 1
del graph.node[:]
graph.node.extend(keep_nodes)
init_names = {t.name for t in graph.initializer}
for t in list(inits_by_name.values()):
    if t.name not in init_names:
        graph.initializer.append(t)
# Very wide Concats (the decoder tiles the image into 1024 patches) are rejected
# by OMG; concatenation is associative, so build a 32-ary tree instead.
wide_concats = 0
keep_nodes = []
for n in graph.node:
    if n.op_type != "Concat" or len(n.input) <= 64:
        keep_nodes.append(n)
        continue
    axis = next((helper.get_attribute_value(a) for a in n.attribute if a.name == "axis"), 0)
    cur, level = list(n.input), 0
    while len(cur) > 32:
        nxt = []
        for i in range(0, len(cur), 32):
            chunk = cur[i:i + 32]
            if len(chunk) == 1:
                nxt.append(chunk[0])
                continue
            out = f"{n.name}_tree{level}_{i}"
            keep_nodes.append(helper.make_node("Concat", chunk, [out], name=out, axis=axis))
            nxt.append(out)
        cur, level = nxt, level + 1
    keep_nodes.append(helper.make_node("Concat", cur, list(n.output), name=n.name, axis=axis))
    wide_concats += 1
del graph.node[:]
graph.node.extend(keep_nodes)
print(f"round 2: identity Resizes {id_resizes}, Split->Slice {splits}, wide Concat trees {wide_concats}")

stub_model = build_stub()
if os.environ.get("BIREFNET_DUMP_STUB"):
    onnx.save(stub_model, dst + ".stub.onnx")
final_shapes = infer_shapes(stub_model)
stub_outputs = {o for n in stub_model.graph.node for o in n.output}
symbolic = sorted(t for t, d in final_shapes.items() if any(x is None for x in d) and t in stub_outputs)
sess = ort.InferenceSession(stub_model.SerializeToString(), providers=["CPUExecutionProvider"])
input_name, output_name = graph.input[0].name, graph.output[0].name
if host_input:
    x = np.fromfile(host_input, dtype=np.float32).reshape(shape_of[input_name])
else:
    x = np.random.default_rng(0).standard_normal(shape_of[input_name]).astype(np.float32)
try:
    outs = sess.run([output_name] + symbolic, {input_name: x})
except Exception as exc:  # diagnose the offending node before giving up
    import re
    print("ORT error:", str(exc)[:700])
    m_name = re.search(r"Name:'([^']+)'", str(exc))
    bad = next((n for n in stub_nodes if m_name and n.name == m_name.group(1)), None)
    if bad is not None:
        print("ORT failed at", bad.op_type, bad.name)
        for i in bad.input:
            v = next((t for t in stub_inits if t.name == i), None) or next((t for t in graph.initializer if t.name == i), None)
            print("   in", i[-70:], numpy_helper.to_array(v).tolist() if v is not None else final_shapes.get(i))
    raise
measured_final = dict(zip(symbolic, [list(o.shape) for o in outs[1:]]))
del graph.value_info[:]
final_tensors = {i.name for i in graph.input} | {o for n in graph.node for o in n.output}
for name, dims in {**final_shapes, **measured_final}.items():
    if name in final_tensors and all(d is not None for d in dims) and name not in {o.name for o in graph.output}:
        graph.value_info.append(helper.make_tensor_value_info(name, etype_of.get(name, TensorProto.FLOAT), dims))
if host_input:
    ref_sess = ort.InferenceSession(orig_model_for_shapes.SerializeToString(), providers=["CPUExecutionProvider"])
    ref = ref_sess.run([orig_model_for_shapes.graph.output[0].name], {orig_model_for_shapes.graph.input[0].name: x})[0].ravel()
    got = outs[0].ravel()
    finite = np.isfinite(got)
    cos = float(ref[finite] @ got[finite] / (np.linalg.norm(ref[finite]) * np.linalg.norm(got[finite]) + 1e-30))
    print(f"host rewrite check vs original: cos {cos:.7f} maxdiff {float(np.abs(ref - got).max()):.6f} "
          f"nonfinite {int((~finite).sum())} ref[{ref.min():.4f},{ref.max():.4f}] got[{got.min():.4f},{got.max():.4f}]")
print(f"declared static shapes: {len(graph.value_info)} tensors ({len(symbolic)} measured by ORT)")

onnx.save(model, dst)
ops = Counter(n.op_type for n in graph.node)
remaining_dyn = sum(1 for n in new_nodes if n.op_type == "Resize" and not (len(n.input) > 3 and n.input[3].endswith("_sizes_const")))
print(f"blocks replaced {replaced_blocks}, GlobalAveragePool replaced {replaced_gaps}, static Resize sizes {fixed_resizes}, "
      f"dynamic left {remaining_dyn}, ORT-filled shapes {ort_filled}")
print(f"nodes {len(keep)} (from {len(new_nodes) + 0}), initializers {len(inits)}")
print("remaining GatherND", ops.get("GatherND", 0), "GlobalAveragePool", ops.get("GlobalAveragePool", 0),
      "DeformableSample", ops.get("DeformableSample", 0))
print(dst)
