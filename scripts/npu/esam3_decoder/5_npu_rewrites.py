"""Step 5: rewrite the transformer so that OMG finds no unsupported nodes.

The rewrites follow the recipes recorded in docs/npu/ESAM3_DECODER_CANN92.md
(Rounds 41-52) and only touch patterns the device rejects:
  A. Unsqueeze -> Transpose(5-D) -> Squeeze collapses to one 4-D Transpose
     when the unsqueezed axis is the squeezed one (13 attention blocks).
  B. The 5-D pairwise outer-sum  out[i, j] = A[i] + B[j]  becomes 4-D:
     A goes through a constant block one-hot MatMul (index p // n_j) and B
     is tiled (ONNX Tile varies fastest: index p % n_j); 5 decoder blocks.
  C. dot_prod_scoring: Cast(Not(mask)) -> Where(mask, zeros, ones);
     ReduceSum(axis 0) -> MatMul with a ones row; Expand -> Tile.
  D. For the remaining unsupported Add/Sub/Mul/Div nodes the operands are
     tiled to the output shape (constants are pre-broadcast) and a
     batch-broadcast MatMul gets its lower-rank operand padded and tiled,
     because the NPUCL store rejects such broadcasting.
  X. (optional, not needed) Gemm with a narrow weight -> MatMul + Add.

usage: 5_npu_rewrites.py <esam3_dec_tf.onnx> <unsupported.txt> <out.onnx> [A,B,C,D]
       The 4th argument is a bare comma-separated list of passes (no "passes="
       prefix; with the prefix pass A silently does not run).
  D2  variant of D that tiles only the smaller operand of each binary op and
      leaves the other one broadcastable.  On X90 (2026-12-29) the result is
      still rejected for the Sub nodes and the one batch MatMul, so it needs a
      second D round; the final model runs at the same speed as the plain D
      build (1820-1835 ms vs 1832 ms) with identical outputs.  Kept for
      experiments, not used by the production build.
  A2  trios that A cannot collapse followed by constant-index Gathers become
      Gathers on the original axis.  Not needed for the ESAM3 decoder once the
      Constant-fed axes are resolved (A then covers all 13 trios).
  P   XE90 only: the encoder self-attention MatMul A x V with V of 32 columns
      computes with V repeated to 128 columns and slices the result (the N = 32
      kernel reads the huge A inefficiently on XE90).  Run P2 after it.
  P2  XE90 only: folds the 4x repetition of pass P into the Gemm that produces
      V, so no runtime Concat is needed.  XE90 decoder 3.50 s -> 2.17 s with
      bit-identical outputs (2026-12-29).
"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, unsupported_path, dst = sys.argv[1], sys.argv[2], sys.argv[3]
enabled = set((sys.argv[4] if len(sys.argv) > 4 else "A,B,C,D").split(","))
unsupported = set()
for line in open(unsupported_path, encoding="utf-8"):
    parts = line.split()
    if len(parts) == 2:
        unsupported.add(parts[1])

model = onnx.shape_inference.infer_shapes(onnx.load(src))
g = model.graph
value_info = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}
inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
nodes = list(g.node)
# Constant producers never change, so axes_of() can resolve them from a
# snapshot of the original graph.
by_out = {o: n for n in nodes for o in n.output}
new_inits = []
counter = collections.Counter()
stats = collections.Counter()


def fresh(prefix):
    # The script may run twice on the same graph (round 2 after D2); never
    # reuse a name that an earlier round already created.
    taken = {n.name for n in nodes} | {o for n in nodes for o in n.output} | set(inits)
    while True:
        counter[prefix] += 1
        name = "/npu_rw/%s_%d" % (prefix, counter[prefix])
        if name not in taken:
            return name


def add_init(array):
    t = numpy_helper.from_array(np.ascontiguousarray(array), fresh("c"))
    new_inits.append(t)
    inits[t.name] = numpy_helper.to_array(t)
    return t.name


def shape_of(name):
    if name in inits:
        return list(inits[name].shape)
    v = value_info.get(name)
    if v is None:
        return None
    dims = [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
    return None if any(d is None for d in dims) else dims


def consumers_of(name):
    return [n for n in nodes if name in n.input]


def axes_of(node):
    a = inits.get(node.input[1])
    if a is None and node.input[1] in by_out:
        # opset >= 13 may feed the axes from a Constant node instead of an
        # initializer (the ESAM3 export does); resolve it.
        c = by_out[node.input[1]]
        if c.op_type == "Constant":
            a = numpy_helper.to_array(next(at.t for at in c.attribute if at.name == "value"))
    return None if a is None or a.size != 1 else int(a.reshape(-1)[0])


def pass_a():
    """Unsqueeze -> Transpose(5-D) -> Squeeze  ==>  one 4-D Transpose."""
    global nodes
    by_out = {o: n for n in nodes for o in n.output}
    drop = set()
    for n in nodes:
        if n.op_type != "Transpose":
            continue
        perm = list(next(a.ints for a in n.attribute if a.name == "perm"))
        if len(perm) != 5:
            continue
        u_node = by_out.get(n.input[0])
        users = consumers_of(n.output[0])
        if u_node is None or u_node.op_type != "Unsqueeze" or len(users) != 1 or users[0].op_type != "Squeeze":
            continue
        u, s = axes_of(u_node), axes_of(users[0])
        if u is None or s is None or perm.index(u) != s:
            continue
        perm4 = [d - 1 if d > u else d for d in perm if d != u]
        t = helper.make_node("Transpose", [u_node.input[0]], list(users[0].output), perm=perm4, name=fresh("transpose4d"))
        nodes[nodes.index(users[0])] = t
        drop.update({u_node.name, n.name})
        stats["A trio->Transpose4d"] += 1
    nodes = [n for n in nodes if n.name not in drop]


def pass_a2():
    """Unsqueeze -> Transpose(5-D) -> Squeeze -> Gather(i, axis 0)  ==>  Gather(x, i, axis k).

    The trios that pass A cannot collapse move the unsqueezed axis somewhere
    else; here every consumer is a constant-index Gather on the resulting
    axis 0, which selects one index of a real axis of the 4-D input.  Such a
    selection does not need the transpose at all."""
    global nodes
    drop = set()
    by_out = {o: n for n in nodes for o in n.output}
    for n in nodes:
        if n.op_type != "Transpose":
            continue
        perm = list(next(a.ints for a in n.attribute if a.name == "perm"))
        if len(perm) != 5:
            continue
        u_node = by_out.get(n.input[0])
        users = consumers_of(n.output[0])
        if (u_node is None or u_node.op_type != "Unsqueeze" or len(users) != 1
                or users[0].op_type != "Squeeze" or perm.index(0) == 3):
            continue
        src_axis = perm[0] - 1 if perm[0] > 0 else perm[0]
        gathers = consumers_of(users[0].output[0])
        if not gathers or any(g.op_type != "Gather" or g.input[1] not in inits for g in gathers):
            continue
        for g in gathers:
            axis_attr = [a.i for a in g.attribute if a.name == "axis"]
            if axis_attr and axis_attr[0] != 0:
                break
            new = helper.make_node("Gather", [u_node.input[0], g.input[1]], list(g.output), axis=src_axis,
                                  name=fresh("pair_gather"))
            nodes[nodes.index(g)] = new
            drop.update({u_node.name, n.name, users[0].name})
            stats["A2 trio+Gather->Gather(axis k)"] += 1
    nodes = [n for n in nodes if n.name not in drop]


def pass_b():
    """5-D outer-sum  ==>  Tile (p // n_j) + one-hot MatMul (p % n_j)."""
    global nodes
    by_out = {o: n for n in nodes for o in n.output}
    drop = set()
    for n in list(nodes):
        if n.op_type != "Add":
            continue
        out_shape = shape_of(n.output[0])
        if out_shape is None or len(out_shape) != 5:
            continue
        ups = [by_out.get(i) for i in n.input]
        users = consumers_of(n.output[0])
        if any(u is None or u.op_type != "Unsqueeze" for u in ups) or len(users) != 1 or users[0].op_type != "Reshape":
            continue
        reshape = users[0]
        flat_shape = shape_of(reshape.output[0])
        axes = [axes_of(u) for u in ups]
        if flat_shape is None or len(flat_shape) != 4 or None in axes:
            continue
        # The operand unsqueezed at the larger axis keeps the first of the two
        # new dimensions (i = p // n_j); the other varies fastest (j = p % n_j).
        a_idx, b_idx = (0, 1) if axes[0] > axes[1] else (1, 0)
        a_ups, b_ups = ups[a_idx], ups[b_idx]
        lead, (n_i, n_j, last) = out_shape[:2], out_shape[2:]
        if n_i * n_j != flat_shape[2] or shape_of(a_ups.input[0]) != lead + [n_i, last] or shape_of(b_ups.input[0]) != lead + [n_j, last]:
            print("outer-sum: unexpected shapes", n.name, out_shape, flat_shape)
            continue
        # ONNX Tile repeats the whole tensor, so its value varies fastest along
        # the tiled axis (index p % n_j): that is the B role. The A role
        # (p // n_j) needs the constant block one-hot MatMul.
        onehot = np.repeat(np.eye(n_i, dtype=np.float32), n_j, axis=1)  # row i selects p with p // n_j == i
        mm_a, ta, t2 = fresh("outer_a_mm"), fresh("outer_a_t"), fresh("outer_a_out")
        tiled_b = fresh("outer_b_tile")
        b_nodes = [
            helper.make_node("Tile", [b_ups.input[0], add_init(np.array([1, 1, n_i, 1], np.int64))], [tiled_b], name=fresh("outer_b_tile_node")),
        ]
        block = [
            helper.make_node("Transpose", [a_ups.input[0]], [ta], perm=[0, 1, 3, 2], name=fresh("outer_a_t1")),
            helper.make_node("MatMul", [ta, add_init(onehot)], [mm_a], name=fresh("outer_a_matmul")),
            helper.make_node("Transpose", [mm_a], [t2], perm=[0, 1, 3, 2], name=fresh("outer_a_t2")),
            *b_nodes,
            helper.make_node("Add", [t2, tiled_b], list(reshape.output), name=fresh("outer_add")),
        ]
        pos = nodes.index(reshape)
        nodes[pos:pos] = block
        drop.update({n.name, reshape.name, a_ups.name, b_ups.name})
        stats["B outer-sum->4D"] += 1
    nodes = [n for n in nodes if n.name not in drop]


def pass_c():
    """dot_prod_scoring helpers and Expand."""
    global nodes
    drop = set()
    for n in list(nodes):
        if n.op_type == "Cast":
            by_out = {o: x for x in nodes for o in x.output}
            p = by_out.get(n.input[0])
            cond_shape = shape_of(n.input[0])
            if p is not None and p.op_type == "Not" and cond_shape is not None and consumers_of(p.output[0]) == [n]:
                w = helper.make_node(
                    "Where",
                    [p.input[0], add_init(np.zeros(cond_shape, np.float32)), add_init(np.ones(cond_shape, np.float32))],
                    list(n.output),
                    name=fresh("not_cast_where"),
                )
                nodes[nodes.index(n)] = w
                drop.update({p.name, n.name})
                stats["C Cast(Not)->Where"] += 1
                continue
        if n.op_type == "ReduceSum":
            keep = next((a.i for a in n.attribute if a.name == "keepdims"), 1)
            in_shape, out_shape = shape_of(n.input[0]), shape_of(n.output[0])
            axis = axes_of(n) if len(n.input) > 1 else None
            if axis == 0 and keep == 0 and in_shape and out_shape and len(out_shape) == 2 and out_shape[0] == 1 and int(np.prod(in_shape[1:])) == out_shape[1]:
                r = fresh("rs_reshape")
                block = [
                    helper.make_node("Reshape", [n.input[0], add_init(np.array([in_shape[0], out_shape[1]], np.int64))], [r], name=fresh("rs_reshape_node")),
                    helper.make_node("MatMul", [add_init(np.ones((1, in_shape[0]), np.float32)), r], list(n.output), name=fresh("rs_matmul_node")),
                ]
                pos = nodes.index(n)
                nodes[pos:pos] = block
                drop.add(n.name)
                stats["C ReduceSum->MatMul(ones)"] += 1
                continue
        if n.op_type == "Expand":
            in_shape, out_shape = shape_of(n.input[0]), shape_of(n.output[0])
            if in_shape and out_shape and len(in_shape) == len(out_shape) and all(o % s == 0 for o, s in zip(out_shape, in_shape)):
                t = helper.make_node("Tile", [n.input[0], add_init(np.array([o // s for o, s in zip(out_shape, in_shape)], np.int64))], list(n.output), name=fresh("expand_tile"))
                nodes[nodes.index(n)] = t
                stats["C Expand->Tile"] += 1
    nodes = [n for n in nodes if n.name not in drop]


def pass_d():
    """Tile the operands of the remaining unsupported broadcast nodes."""
    shared_consts = {}
    for n in list(nodes):
        if n.op_type == "MatMul" and n.name in unsupported:
            # npucl BatchMatMul has no batch broadcast: pad the lower-rank
            # operand and tile its batch dimensions to the other operand's.
            shapes = [shape_of(n.input[0]), shape_of(n.input[1])]
            if None in shapes or len(shapes[0]) < 3 or len(shapes[1]) < 3:
                continue
            for k in (0, 1):
                s, other = shapes[k], shapes[1 - k]
                nb = len(other) - 2
                if len(s) - 2 > nb:
                    continue
                aligned = [1] * (nb - (len(s) - 2)) + s[:-2]
                reps = [o // a for o, a in zip(other[:-2], aligned)]
                if aligned == other[:-2]:
                    continue
                op_name = n.input[k]
                if aligned != s[:-2]:
                    op_name = fresh("mm_reshape")
                    nodes.insert(nodes.index(n), helper.make_node("Reshape", [n.input[k], add_init(np.array(aligned + s[-2:], np.int64))], [op_name], name=fresh("mm_reshape_node")))
                if not all(r == 1 for r in reps):
                    t = fresh("mm_tile")
                    nodes.insert(nodes.index(n), helper.make_node("Tile", [op_name, add_init(np.array(reps + [1, 1], np.int64))], [t], name=fresh("mm_tile_node")))
                    op_name = t
                n.input[k] = op_name
                stats["D MatMul batch pad/Tile"] += 1
        if n.op_type not in {"Add", "Sub", "Mul", "Div"} or n.name not in unsupported:
            continue
        out_shape = shape_of(n.output[0])
        if out_shape is None:
            # Round 2 after D2: shape inference no longer crosses the inserted
            # Tile nodes, so take the full output shape from the operand that
            # D2 already tiled.
            by_out_now = {o: m for m in nodes for o in m.output}
            for k in (0, 1):
                prod = by_out_now.get(n.input[k])
                if prod is not None and prod.op_type == "Tile" and prod.input[0] in value_info:
                    base = shape_of(prod.input[0])
                    reps = inits.get(prod.input[1])
                    if base is not None and reps is not None:
                        out_shape = [b * int(r) for b, r in zip(base, reps.reshape(-1))]
        if out_shape is None:
            print("D: no static output shape for", n.name)
            continue
        # D2: tile only the smaller operand and leave the other one in its
        # broadcastable shape.  The device has add/mul/div kernels for
        # NHW/HW and C broadcasts; tiling both operands (the original D) was
        # only needed because the store rejects the double-broadcast case.
        single = "D2" in enabled and n.name in unsupported
        order = (0, 1)
        if single:
            def elems(k):
                s = inits[n.input[k]].shape if n.input[k] in inits else shape_of(n.input[k])
                return int(np.prod(s)) if s is not None else 0
            if elems(0) and elems(1):
                order = (0,) if elems(0) <= elems(1) else (1,)
            else:
                single = False
        for k in order:
            name = n.input[k]
            arr = inits.get(name)
            s = list(arr.shape) if arr is not None else shape_of(name)
            if s is None:
                print("D: no static shape for operand", name, "of", n.name)
                continue
            aligned = [1] * (len(out_shape) - len(s)) + s
            reps = [o // ss for o, ss in zip(out_shape, aligned)]
            if all(r == 1 for r in reps):
                continue
            op_name = name
            if aligned != s:
                # A constant is only reshaped; it is tiled at run time like any
                # other operand, because a pre-broadcast large constant fed
                # straight into an element wise op is mis-read on the device.
                if arr is not None:
                    op_name = add_init(arr.reshape(aligned))
                else:
                    op_name = fresh("bc_reshape")
                    nodes.insert(nodes.index(n), helper.make_node("Reshape", [name, add_init(np.array(aligned, np.int64))], [op_name], name=fresh("bc_reshape_node")))
            t = fresh("bc2_tile" if single else "bc_tile")
            nodes.insert(nodes.index(n), helper.make_node("Tile", [op_name, add_init(np.array(reps, np.int64))], [t], name=fresh("bc_tile_node")))
            n.input[k] = t
            stats["D2 single Tile" if single else "D operand Tile" + (" (const)" if arr is not None else "")] += 1


def pass_x():
    """Gemm with a very narrow weight (N <= 8) -> MatMul + Add.
    In the complete graph the device returns saturated garbage for such a Gemm
    (bbox_embed head, N = 4) although the same Gemm is correct in a pruned
    graph, i.e. a fusion/context effect; MatMul + Add avoids it."""
    global nodes
    drop = set()
    for n in list(nodes):
        if n.op_type != "Gemm":
            continue
        w = inits.get(n.input[1])
        if w is None or w.ndim != 2 or w.shape[1] > 8:
            continue
        attrs = {a.name: (a.i if a.type == 2 else a.f) for a in n.attribute}
        if attrs.get("transA", 0) or attrs.get("transB", 0) or attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0:
            continue
        mm = fresh("gemm_mm")
        bias = n.input[2] if len(n.input) > 2 and n.input[2] else add_init(np.zeros((w.shape[1],), np.float32))
        mul = helper.make_node("MatMul", [n.input[0], n.input[1]], [mm], name=fresh("gemm_matmul"))
        add = helper.make_node("Add", [mm, bias], list(n.output), name=fresh("gemm_add"))
        pos = nodes.index(n)
        nodes[pos:pos] = [mul, add]
        drop.add(n.name)
        stats["X narrow Gemm->MatMul+Add"] += 1
    nodes = [n for n in nodes if n.name not in drop]


def pass_p():
    """MatMul(A[..., M, K], V[..., K, 32]) with a huge A -> V repeated to 128
    columns, MatMul, Slice back to 32 (XE90 build only).

    On XE90 the BatchMatMul kernel for N = 32 reads A inefficiently: measured
    2026-12-29 with one attention head, [5184, 5184] x [5184, 32] takes 37 ms
    against 14 ms with N = 128; on X90 the plain form is faster (12 ms vs
    17 ms), so the pass is not applied to the `.omc`. The first 32 output
    columns do not depend on the extra columns, so the result is unchanged
    (device outputs identical to the plain form in the micro test)."""
    global nodes
    for n in list(nodes):
        if n.op_type != "MatMul":
            continue
        a_shape, v_shape = shape_of(n.input[0]), shape_of(n.input[1])
        if not a_shape or not v_shape or len(a_shape) < 3 or len(v_shape) != len(a_shape):
            continue
        m, k, nv = a_shape[-2], a_shape[-1], v_shape[-1]
        if nv != 32 or k < 4096 or m < 1024:
            continue
        v = n.input[1]
        concat = helper.make_node("Concat", [v, v, v, v], [fresh("padv_concat")], axis=-1, name=fresh("padv_concat_node"))
        mm = helper.make_node("MatMul", [n.input[0], concat.output[0]], [fresh("padv_mm")], name=fresh("padv_mm_node"))
        sl = helper.make_node(
            "Slice", [mm.output[0], add_init(np.array([0], np.int64)), add_init(np.array([32], np.int64)), add_init(np.array([-1], np.int64))],
            list(n.output), name=n.name,
        )
        # Earlier replacements changed the list length, so look the node up.
        index = next(i for i, x in enumerate(nodes) if x is n)
        nodes[index:index + 1] = [concat, mm, sl]
        stats["P narrow-V MatMul pad128"] += 1


def pass_p2():
    """Like P, but the 4x repetition of V is folded into the Gemm that produces
    V (XE90 build only): its weight columns are repeated per head, so the
    runtime Concat of pass P (about 30 ms per layer) disappears.

    V[b, h, n, c] comes from Gemm(x[n, in], W[in, h * 32 + c]) reshaped to
    [n, 8, 32] and transposed to [8, n, 32].  With W'[:, h * 128 + j] =
    W[:, h * 32 + (j % 32)] the same chain yields [8, n, 128] whose columns
    j and j % 32 are equal; the MatMul result is sliced back to 32."""
    global nodes
    by_out = {o: n for n in nodes for o in n.output}
    for n in list(nodes):
        if n.op_type != "MatMul" or "padv_mm" not in n.name:
            continue
        v = n.input[1]
        concat = by_out.get(v)
        if concat is None or concat.op_type != "Concat" or len(concat.input) != 4:
            continue
        v = concat.input[0]
        r2, t, r1, gemm = by_out.get(v), None, None, None
        if r2 is None or r2.op_type != "Reshape":
            continue
        t = by_out.get(r2.input[0])
        if t is None or t.op_type != "Transpose" or list(next(a.ints for a in t.attribute if a.name == "perm")) != [1, 0, 2]:
            continue
        r1 = by_out.get(t.input[0])
        if r1 is None or r1.op_type != "Reshape":
            continue
        gemm = by_out.get(r1.input[0])
        if (gemm is None or gemm.op_type != "Gemm" or gemm.input[1] not in inits or gemm.input[2] not in inits
                or any(a.name in ("transA", "transB", "alpha", "beta") and a.i != 0 and a.name.startswith("trans") for a in gemm.attribute)):
            continue
        w, b = inits[gemm.input[1]], inits[gemm.input[2]]
        if w.ndim != 2 or w.shape[1] != b.size or w.shape[1] % 8:
            continue
        heads = w.shape[1] // 32
        w3 = w.reshape(w.shape[0], heads, 32)
        b3 = b.reshape(heads, 32)
        w2 = np.tile(w3, (1, 1, 4)).reshape(w.shape[0], heads * 128)
        b2 = np.tile(b3, (1, 4)).reshape(heads * 128)
        n_dim, in_dim = shape_of(gemm.input[0])[-2:]
        gemm.input[1] = add_init(np.ascontiguousarray(w2))
        gemm.input[2] = add_init(np.ascontiguousarray(b2))
        r1.input[1] = add_init(np.array([n_dim, heads, 128], np.int64))
        r2.input[1] = add_init(np.array([1, heads, n_dim, 128], np.int64))
        # Drop the Concat: the MatMul reads the padded V directly.
        n.input[1] = v
        nodes = [x for x in nodes if x is not concat]
        stats["P2 V repetition folded into the projection"] += 1


for name, fn in (("A", pass_a), ("A2", pass_a2), ("B", pass_b), ("C", pass_c), ("D", pass_d), ("D2", pass_d), ("X", pass_x), ("P", pass_p), ("P2", pass_p2)):
    if name in enabled:
        fn()

used = {i for n in nodes for i in n.input}
kept = [i for i in list(g.initializer) + new_inits if i.name in used]
graph = helper.make_graph(nodes, g.name, list(g.input), list(g.output), initializer=kept)
out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-esam3-decoder-npu-rewrites")
onnx.checker.check_model(out)
onnx.save(out, dst)
print("rewrites:", dict(stats))
print("saved", dst, "nodes", len(nodes))
