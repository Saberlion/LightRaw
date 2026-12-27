"""Split the DeformableSample-rewritten BiRefNet into standard-op phases and
single-op kernel pieces for the X90 host chain.

OMG on this SDK compiles standard operators only (its ONNX pre-checker never
learns custom op types) while ATC has no built-in kernel store (custom ops
only), so a mixed graph cannot be compiled by either tool. The standard graph
stays connected around every DeformableSample group (the stage input feeds
both the deformable attention and its side branch), so connectivity cannot
split it. Instead each standard node is levelled by data-flow reachability:
  piece = number of decoder stages whose kernel output the node depends on
The decoder blocks are chained (block 0, then blocks 4, 3, 2, 1, each fed by
the previous block fused with backbone features), so this puts the backbone and
block 0's kernel-feeding ops in piece 0, block k's post-kernel ops together
with the next block's kernel-feeding ops in one piece, and the output head in
the last piece: 6 phases, with the 20 kernel groups between them (26 steps).

usage: python birefnet_split_chain.py <birefnet_ds.onnx> <out_dir>
Writes <out_dir>/chain.json, phase_<i>.onnx and kernel_<Hp>x<K>.onnx.
"""
import json
import os
import sys
from collections import defaultdict

import onnx
from onnx import TensorProto, helper, numpy_helper

src, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
model = onnx.load(src)
graph = model.graph
inferred = onnx.shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
vi = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
init_names = {t.name for t in graph.initializer}

# The rewriter persists ORT-measured shapes of the kernel interface tensors
# (ONNX inference loses them behind the symbolic batch dim of stages 1-4).
shapes_json = src + ".shapes.json"
if os.path.exists(shapes_json):
    with open(shapes_json) as f:
        for name, dims in json.load(f).items():
            if name.endswith("/Add_output_0"):
                p = name[: -len("Add_output_0")]
                k, h, w = dims[2], dims[4], dims[5]
                vi[p + "Add4d_output_0"] = helper.make_tensor_value_info(p + "Add4d_output_0", TensorProto.FLOAT, [1, 2 * k, h, w])
            else:
                vi[name] = helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)
                cast_name = name[: -len("Pad_output_0")] + "ds_feat_f16" if name.endswith("/Pad_output_0") else name[: -len("Mul_output_0")] + "ds_mod_f16"
                vi[cast_name] = helper.make_tensor_value_info(cast_name, TensorProto.FLOAT16, dims)


producer_all = {o: n for n in graph.node for o in n.output}
init_by_name = {t.name: t for t in graph.initializer}


def dims_of(name, depth=0):
    """Static dims of a tensor. Only the batch axis may be symbolic (it is the
    fixed value 1 in this export); a symbolic spatial/channel dim is a bug.
    Tensors whose inferred shape is empty fall back to their producer: a Resize
    with a constant `sizes` (written by the rewriter), or any op that keeps its
    first input's shape (Cast, elementwise)."""
    if name not in vi:
        raise SystemExit(f"no shape info for boundary tensor {name}")
    dims = []
    for axis, d in enumerate(vi[name].type.tensor_type.shape.dim):
        if d.HasField("dim_value"):
            dims.append(d.dim_value)
        elif axis == 0:
            dims.append(1)
        else:
            raise SystemExit(f"symbolic dim {d.dim_param} on axis {axis} of {name}")
    if dims:
        return dims
    node = producer_all.get(name)
    if node is None or depth > 16:
        raise SystemExit(f"no shape info for boundary tensor {name}")
    if node.op_type == "Resize" and node.input[3] in init_by_name:
        return [int(d) for d in numpy_helper.to_array(init_by_name[node.input[3]])]
    return dims_of(node.input[0], depth + 1)


# DeformableSample is a custom op, so ONNX shape inference cannot size its
# output. Register the kernel outputs explicitly as [1, C*K, H, W] fp16.
for n in graph.node:
    if n.op_type != "DeformableSample":
        continue
    p = n.name[: -len("DeformableSample")]
    fs, ls, ms = dims_of(p + "Pad_output_0"), dims_of(p + "Add4d_output_0"), dims_of(p + "Mul_output_0")
    k = ls[1] // 2
    assert ms[1] == k and ms[2] == ls[2] and ms[3] == ls[3], (ms, ls)
    vi[p + "ds_out_f16"] = helper.make_tensor_value_info(p + "ds_out_f16", TensorProto.FLOAT16, [1, fs[1] * k, ls[2], ls[3]])

# Kernel groups: only the DeformableSample node itself. Its fp16 input casts
# stay with the preceding phase (which then emits fp16 directly) and the fp32
# output cast with the following phase, so every boundary tensor already has
# the dtype its consumer needs and the chain runs on device without host casts.
group_of = {}
for n in graph.node:
    if n.op_type == "DeformableSample":
        group_of[n.name] = n.name
producer = {o: n for n in graph.node for o in n.output}
consumers = defaultdict(list)
for n in graph.node:
    for i in n.input:
        if i:
            consumers[i].append(n)


def stage_of(group_name):
    if "squeeze_module." in group_name:
        return int(group_name.split("squeeze_module.")[1].split("/")[0])
    return int(group_name.split("decoder_block")[1].split("/")[0])


stage_input = {}
for g in set(group_of.values()):
    stage_input.setdefault(stage_of(g), g.split("/dec_att/")[0] + "/relu_in/Relu_output_0")
stages = sorted(stage_input)
assert stages == list(range(len(stages))), stages


def dependents(source_names):
    """Standard nodes that transitively consume any of source_names."""
    hit = set()
    stack = list(source_names)
    seen = set(stack)
    while stack:
        t = stack.pop()
        for c in consumers.get(t, []):
            if c.name in group_of:
                # Kernel groups are not standard nodes, but data flows through
                # them: keep propagating along their outputs.
                for o in c.output:
                    if o not in seen:
                        seen.add(o)
                        stack.append(o)
                continue
            hit.add(c.name)
            for o in c.output:
                if o not in seen:
                    seen.add(o)
                    stack.append(o)
    return hit


kernel_out_by_stage = defaultdict(list)
for n in graph.node:
    if n.op_type == "DeformableSample":
        kernel_out_by_stage[stage_of(n.name)].append(n.output[0])
dep_k = [dependents(kernel_out_by_stage[s]) for s in stages]

node_piece = {}
for n in graph.node:
    if n.name in group_of:
        continue
    node_piece[n.name] = sum(1 for s in stages if n.name in dep_k[s])
n_phases = max(node_piece.values()) + 1
print("phases:", n_phases, "kernel groups:", len(set(group_of.values())), "stages:", stages)

# Pieces: ("phase", idx) or ("kernel", group). Interfaces by tensor name.
piece_inputs = defaultdict(set)
piece_outputs = defaultdict(set)
graph_out = {o.name for o in graph.output}


def other(pname, piece):
    return (pname in group_of and group_of[pname] != piece[1]) or (pname not in group_of and node_piece[pname] != piece[1])


for n in graph.node:
    if n.op_type == "Constant":
        continue  # copied into every consuming phase; never a boundary tensor
    piece = ("kernel", group_of[n.name]) if n.name in group_of else ("phase", node_piece[n.name])
    for i in n.input:
        if not i or i in init_names or (i in producer and producer[i].op_type == "Constant"):
            # Initializers and Constant nodes travel with their consumers.
            continue
        p = producer.get(i)
        if p is None or other(p.name, piece):
            piece_inputs[piece].add(i)
    for o in n.output:
        if o in graph_out or any(other(c.name, piece) for c in consumers[o]):
            piece_outputs[piece].add(o)

producer_piece = {o: piece for piece, outs in piece_outputs.items() for o in outs}
deps = defaultdict(set)
for piece, ins in piece_inputs.items():
    for i in ins:
        if i in producer_piece:
            deps[piece].add(producer_piece[i])
order, done, pending = [], set(), list(piece_inputs.keys())
while pending:
    progressed = False
    for piece in list(pending):
        if deps[piece] <= done:
            order.append(piece)
            done.add(piece)
            pending.remove(piece)
            progressed = True
    if not progressed:
        raise SystemExit(f"cycle among pieces: {pending}")


def value_info(name):
    v = vi.get(name)
    if v is None:
        raise SystemExit(f"no shape info for boundary tensor {name}")
    return helper.make_tensor_value_info(name, v.type.tensor_type.elem_type, dims_of(name))


def tensor_shape(name):
    return dims_of(name)


opset17 = [helper.make_opsetid("", 17)]
chain = []
kernel_seen = {}
phase_counter = 0
for piece in order:
    kind, key = piece
    if kind == "phase":
        # Constant nodes are never placed by piece; they are copied below.
        nodes = [n for n in graph.node if n.name not in group_of and n.op_type != "Constant" and node_piece[n.name] == key]
        node_set = {n.name for n in nodes}
        # Constant nodes have no inputs, so copy each one into every phase that
        # consumes its output (OMG needs Reshape shape inputs to be Constant).
        nodes += [n for n in graph.node if n.op_type == "Constant"
                  and any(c.name in node_set for o in n.output for c in consumers[o])]
        ins, outs = sorted(piece_inputs[piece]), sorted(piece_outputs[piece])
        used_inits = {i for n in nodes for i in n.input if i in init_names}
        inits = [t for t in graph.initializer if t.name in used_inits]
        g = helper.make_graph(nodes, f"phase_{key}", [value_info(i) for i in ins], [value_info(o) for o in outs], initializer=inits)
        m = helper.make_model(g, opset_imports=opset17, producer_name="lightraw-birefnet-chain")
        m.ir_version = model.ir_version
        name = f"phase_{key}.onnx"
        onnx.save(m, os.path.join(out_dir, name))
        chain.append({"step": f"phase_{key}", "kind": "phase", "model": name, "inputs": ins, "outputs": outs})
        print(f"phase_{key}: nodes {len(nodes)}, in {len(ins)}, out {len(outs)}, inits {len(inits)}")
    else:
        p = key[: -len("DeformableSample")]
        feat, loc, mod = p + "ds_feat_f16", p + "Add4d_output_0", p + "ds_mod_f16"
        out = p + "ds_out_f16"
        fs, ls, ms = tensor_shape(feat), tensor_shape(loc), tensor_shape(mod)
        shape_key = (fs[2], fs[3], ls[1] // 2, ls[2], ls[3])
        if shape_key in kernel_seen:
            name = kernel_seen[shape_key]
        else:
            inputs = [
                helper.make_tensor_value_info("feat", TensorProto.FLOAT16, fs),
                helper.make_tensor_value_info("loc", TensorProto.FLOAT, ls),
                helper.make_tensor_value_info("mod", TensorProto.FLOAT16, ms),
            ]
            os_ = tensor_shape(out)
            node = helper.make_node("DeformableSample", ["feat", "loc", "mod"], ["out"], name="deformable_sample")
            g = helper.make_graph([node], f"kernel_{shape_key[0]}x{shape_key[2]}", inputs,
                                  [helper.make_tensor_value_info("out", TensorProto.FLOAT16, os_)])
            m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)], producer_name="lightraw-birefnet-chain")
            m.ir_version = model.ir_version
            name = f"kernel_{shape_key[0]}x{shape_key[2]}.onnx"
            onnx.save(m, os.path.join(out_dir, name))
            kernel_seen[shape_key] = name
        chain.append({"step": f"kernel_{shape_key[0]}x{shape_key[2]}", "kind": "kernel", "model": name,
                      "inputs": {"feat": feat, "loc": loc, "mod": mod}, "outputs": {"out": out}})
        print(f"kernel feat {fs} loc {ls} -> {name}")

with open(os.path.join(out_dir, "chain.json"), "w") as f:
    json.dump({"phases": n_phases, "kernel_groups": len(set(group_of.values())), "unique_kernels": len(kernel_seen),
               "graph_input": [i.name for i in graph.input], "graph_output": [o.name for o in graph.output], "steps": chain}, f, indent=1)
print("unique kernels:", len(kernel_seen), "steps:", len(chain))
