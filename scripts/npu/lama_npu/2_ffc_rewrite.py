"""LaMa for the NPU, step 2: rewrite the 36 spectral (FFC) transforms.

One transform in the export is a chain of 67 nodes built from 5-D
Unsqueeze/Squeeze, MatMuls with the matrix on the left, Transposes, a 5-D
stack, two Gathers and two strided slices (flips). The XE90 device compiler
pushes every one of those forms to the host and then rolls the whole graph
back to the CPU. This script expresses the same math with the forms the NPU
takes (measured with `op_micro.py`):

* MatMul with the activation on the left and a constant on the right
  (`x[..., K] @ M[K, N]`, 3-D or 4-D);
* Transposes that keep the batch axis first, Concat, contiguous Slice, Conv;
* no Unsqueeze/Squeeze, no 5-D tensor, no Gather, no strided slice.

The math of one transform (C channels, H = W, F = W/2 + 1, s = sqrt(H)) on X
[1, C, H, W]; the matrix names are the export's (view_4 = cosH, sin_1, view_6):

  Part 1  Rr = X @ cos / s, Ri = X @ sin / s                          (W axis)
  Part 2  A = (cosH Rr - sinH Ri) / s,  B = (sinH Rr + cosH Ri) / s    (H axis)
  Part 3  [P; Q] = unstack(Relu(Conv1x1(stack(A, B))))
  Part 4  E = (cosH P - view6 Q) / s,   D = (view6 P + cosH Q) / s     (H axis)
  Part 5  cat1 = [E | flip(E[1:-1])],   cat2 = [D | -flip(D[1:-1])]   (Hermitian)
  Part 6  Y = (cosH cat1 - view6 cat2) / s                            (W axis)
  Y is added to X (residual).

What the rewrite does:
* Parts 2 and 4 multiply from the right in the transposed layout [C, F, H]
  (Concat + two MatMuls each) instead of transposing, unsqueezing and
  multiplying from the left.
* Part 3 concatenates A and B along the channel axis and reorders the conv
  weights (input channel c + j*C takes old channel 2c + j; the outputs become
  [P | Q]), then splits P and Q with two contiguous channel slices.
* Parts 5 and 6 collapse into two MatMuls on E and D with F x W matrices: the
  Hermitian flip only permutes rows of the transposed iFFT matrix.
* The divisions by s are folded into constants: cos/s and sin/s, the Part-2
  matrices, and the final matrices (1/s^2: Part 4's and Part 6's).

usage: 2_ffc_rewrite.py <in.onnx> <out.onnx>   (in: output of 1_static.py)"""
import collections
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
# Experiment knob: express the Part-2 matmuls as transposed matmuls
# (M^T @ flat1^T), which the XE90 runtime schedules on the CPU (accurate, slow).
# Used to measure how much of the end-to-end error those two matmuls cause.
PART2_T = os.environ.get("FFC_PART2_T") == "1"
PART2_T_FROM = int(os.environ.get("FFC_PART2_T_FROM", "-1"))  # only blocks with index >= this
PART2_T_TO = int(os.environ.get("FFC_PART2_T_TO", "36"))  # exclusive upper bound
model = onnx.load(src)
inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
          for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
nodes = list(model.graph.node)
by_out = {o: n for n in nodes for o in n.output}
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        if i:
            cons[i].append(n)
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
new_nodes, new_inits, drop = [], [], set()
stats = collections.Counter()


def const_of(name, depth=0):
    if name in inits:
        return inits[name]
    n = by_out.get(name)
    if n is None or depth > 8:
        return None
    if n.op_type == "Constant":
        return numpy_helper.to_array(next(a.t for a in n.attribute if a.name == "value"))
    if n.op_type == "Identity":
        return const_of(n.input[0], depth + 1)
    return None


def shape_of(name):
    s = shapes.get(name)
    return list(inits[name].shape) if s is None and name in inits else s


def add_init(name, array):
    new_inits.append(numpy_helper.from_array(np.ascontiguousarray(np.asarray(array, np.float32)), name))


def add_init_i64(name, values):
    new_inits.append(numpy_helper.from_array(np.array(values, np.int64), name))


def up(tensor, kinds, hop=0):
    """Walk up through producers of the given op types; return the first tensor
    whose producer is not in `kinds` (or None)."""
    n = by_out.get(tensor)
    while n is not None and n.op_type in kinds and hop < 12:
        tensor = n.input[0]
        n = by_out.get(tensor)
        hop += 1
    return tensor if n is not None else None


def descends_from(tensor, ancestor_nodes, hop=0):
    n = by_out.get(tensor)
    if n is None or hop > 14:
        return False
    if n in ancestor_nodes:
        return True
    return any(descends_from(i, ancestor_nodes, hop + 1) for i in n.input if i)


def branch_of(tensor, first, second):
    """0 / 1 when `tensor` descends (through Unsqueeze/Transpose only) from the output of node `first` / `second`."""
    top = up(tensor, ("Unsqueeze", "Transpose"))
    if top is None:
        return None
    n = by_out.get(top)
    if n is first:
        return 0
    if n is second:
        return 1
    return None


def build(tag, op, inputs, output, **attrs):
    node = helper.make_node(op, inputs, [output], name=tag, **attrs)
    new_nodes.append(node)
    return output


transforms = []
used = set()
for entry in nodes:
    if entry.op_type != "MatMul" or entry.name in used:
        continue
    x_name, w_name = entry.input
    w, xs = const_of(w_name), shape_of(x_name)
    if w is None or w.ndim != 2 or xs is None or len(xs) != 4 or xs[2] != xs[3]:
        continue
    siblings = [m for m in cons[x_name] if m is not entry and m.op_type == "MatMul"
                and const_of(m.input[1]) is not None and const_of(m.input[1]).shape == w.shape]
    if len(siblings) != 1:
        continue
    sibling = siblings[0]
    _, C, H, W = xs
    F = w.shape[1]
    if F != W // 2 + 1:
        continue
    s = float(np.sqrt(H))
    divs = []
    for src in (entry, sibling):
        d = [c for c in cons[src.output[0]] if c.op_type == "Div" and const_of(c.input[1]) is not None
             and np.isclose(float(const_of(c.input[1])), s)]
        if len(d) != 1:
            break
        divs.append(d[0])
    if len(divs) != 2:
        stats["skip_div"] += 1
        continue
    div_r, div_i = divs

    # ---- Part 2 ----
    def pair(op):
        hits = []
        for n in nodes:
            if n.op_type != op:
                continue
            mats, branches = [], []
            ok = True
            for i in n.input:
                m = by_out.get(i)
                if m is None or m.op_type != "MatMul" or const_of(m.input[0]) is None:
                    ok = False
                    break
                b = branch_of(m.input[1], div_r, div_i)
                if b is None:
                    ok = False
                    break
                mats.append(const_of(m.input[0]))
                branches.append(b)
            if ok and sorted(branches) == [0, 1]:
                hits.append((n, mats, branches))
        return hits

    sub2, add2 = pair("Sub"), pair("Add")
    if len(sub2) != 1 or len(add2) != 1:
        stats["skip_part2"] += 1
        continue
    (sub2, mA, bA), (add2, mB, bB) = sub2[0], add2[0]
    if bA[0] != 0:
        mA = mA[::-1]
    if bB[0] != 0:
        mB = mB[::-1]
    # A = (mA0 Rr - mA1 Ri) / s  ->  A^T = [Rr^T | Ri^T] @ [[mA0^T], [-mA1^T]] / s
    M_A = np.vstack([mA[0].T, -mA[1].T]) / s
    M_B = np.vstack([mB[0].T, mB[1].T]) / s

    # ---- Part 3 ----
    convs = [c for c in nodes if c.op_type == "Conv" and descends_from(c.input[0], (sub2, add2))]
    if len(convs) != 1:
        stats["skip_part3"] += 1
        continue
    conv = convs[0]
    weight = const_of(conv.input[1])
    bias = const_of(conv.input[2]) if len(conv.input) > 2 else None
    if weight is None or weight.shape[1] != 2 * C or weight.shape[2:] != (1, 1):
        stats["skip_part3_shape"] += 1
        continue
    relu = next((r for r in cons[conv.output[0]] if r.op_type == "Relu"), None)
    if relu is None:
        stats["skip_part3_relu"] += 1
        continue

    # ---- Part 4 ----
    def pq_pair(op):
        hits = []
        for n in nodes:
            if n.op_type != op:
                continue
            mats, idx = [], []
            ok = True
            for i in n.input:
                m = by_out.get(up(i, ("Reshape",)))
                if m is None or m.op_type != "MatMul" or const_of(m.input[0]) is None:
                    ok = False
                    break
                g = by_out.get(up(m.input[1], ("Reshape", "Transpose")))
                if g is None or g.op_type != "Gather" or not descends_from(g.input[0], (relu,)):
                    ok = False
                    break
                mats.append(const_of(m.input[0]))
                idx.append(int(const_of(g.input[1]).reshape(-1)[0]))
            if ok and sorted(idx) == [0, 1]:
                hits.append((n, mats, idx))
        return hits

    sub4, add4 = pq_pair("Sub"), pq_pair("Add")
    if len(sub4) != 1 or len(add4) != 1:
        stats["skip_part4"] += 1
        continue
    (sub4, mE, iE), (add4, mD, iD) = sub4[0], add4[0]
    if iE[0] != 0:
        mE = mE[::-1]
    if iD[0] != 0:
        mD = mD[::-1]
    # E = (mE0 P - mE1 Q) / s ; D = (mD0 P + mD1 Q) / s   (in [P | Q] concat order)
    M_E = np.vstack([mE[0].T, -mE[1].T])
    M_D = np.vstack([mD[0].T, mD[1].T])

    # ---- Parts 5 + 6 ----
    def scaled(op_node):
        d = [c for c in cons[op_node.output[0]] if c.op_type == "Div" and const_of(c.input[1]) is not None
             and np.isclose(float(const_of(c.input[1])), s)]
        return d[0] if len(d) == 1 else None

    div_E, div_D = scaled(sub4), scaled(add4)
    if div_E is None or div_D is None:
        stats["skip_part6"] += 1
        continue
    cats = [n for n in nodes if n.op_type == "Concat" and len(n.input) == 2
            and by_out.get(up(n.input[0], ("Transpose",))) in (div_E, div_D)]
    if len(cats) != 2:
        stats["skip_part6_cat"] += 1
        continue
    finals = [n for n in nodes if n.op_type == "Sub" and all(
        by_out.get(up(i, ("Reshape",))) is not None and by_out[up(i, ("Reshape",))].op_type == "MatMul"
        and const_of(by_out[up(i, ("Reshape",))].input[0]) is not None
        and by_out.get(up(by_out[up(i, ("Reshape",))].input[1], ("Reshape", "Transpose"))) in cats for i in n.input)]
    if len(finals) != 1:
        stats["skip_part6_final"] += 1
        continue
    final = finals[0]
    K = {}
    for i in final.input:
        mm = by_out[up(i, ("Reshape",))]
        cat = by_out[up(mm.input[1], ("Reshape", "Transpose"))]
        src = by_out[up(cat.input[0], ("Transpose",))]
        K[src.name] = const_of(mm.input[0])
    if set(K) != {div_E.name, div_D.name}:
        stats["skip_part6_k"] += 1
        continue
    div_final = scaled(final)
    last = [t for t in cons[div_final.output[0]] if t.op_type == "Transpose"] if div_final is not None else []
    if div_final is None or len(last) != 1:
        stats["skip_part6_final_div"] += 1
        continue
    out_tensor = last[0].output[0]  # Y, added to X
    if shape_of(out_tensor) != [1, C, H, W]:
        stats["skip_part6_shape"] += 1
        continue

    # Hermitian extension as a row permutation of the transposed matrices. The
    # graph builds [E | flip(E[1:-1])] but [D | -flip(D[1:-1])], so the mirrored
    # rows are added for E and subtracted for D. 1/s^2 covers Part 4 and Part 6.
    def hermitian(Kmat, sign):
        Kt = np.asarray(Kmat, np.float64).T  # [W, W] rows w' (input position)
        M = Kt[:F].copy()
        M[1:F - 1] += sign * Kt[W - np.arange(1, F - 1)]
        return M / (s * s)

    M_E6, M_D6 = hermitian(K[div_E.name], +1.0), hermitian(K[div_D.name], -1.0)
    used.update((entry.name, sibling.name))
    transforms.append((entry, sibling, x_name, out_tensor, (C, H, W, F), w, const_of(sibling.input[1]),
                       M_A, M_B, weight, bias, M_E, M_D, M_E6, M_D6, conv))

# ---- build replacements ----
for ti, (entry, sibling, x_name, out_tensor, (C, H, W, F), cos_w, sin_w, M_A, M_B, weight, bias, M_E, M_D, M_E6, M_D6, conv) in enumerate(transforms):
    use_part2_t = PART2_T or (0 <= PART2_T_FROM <= ti < PART2_T_TO)
    tag = "ffc_" + entry.name
    p = tag + "_"
    add_init(p + "k_cos", np.asarray(cos_w, np.float64) / np.sqrt(H))
    add_init(p + "k_sin", np.asarray(sin_w, np.float64) / np.sqrt(H))
    add_init(p + "k_MA", M_A)
    add_init(p + "k_MB", M_B)
    add_init(p + "k_ME", M_E)
    add_init(p + "k_MD", M_D)
    add_init(p + "k_ME6", M_E6)
    add_init(p + "k_MD6", M_D6)
    # conv weights: input channel c + j*C <- old 2c + j; outputs become [P | Q]: c + j*C <- old 2c + j
    w_new = np.empty_like(weight)
    for c in range(C):
        for j in range(2):
            w_new[:, c + j * C] = weight[:, 2 * c + j]
    w_out = np.empty_like(w_new)
    for c in range(C):
        for j in range(2):
            w_out[c + j * C] = w_new[2 * c + j]
    add_init(p + "k_w", w_out)
    conv_inputs = [p + "catc_t", p + "k_w"]
    if bias is not None:
        b_new = np.empty_like(bias)
        for c in range(C):
            for j in range(2):
                b_new[c + j * C] = bias[2 * c + j]
        add_init(p + "k_b", b_new)
        conv_inputs.append(p + "k_b")
    add_init_i64(p + "k_s_flat", [C * F, 2 * H])
    add_init_i64(p + "k_s_4", [1, C, F, H])
    add_init_i64(p + "k_sl_p", [0])
    add_init_i64(p + "k_sl_q", [C])
    add_init_i64(p + "k_sl_e", [2 * C])
    add_init_i64(p + "k_ax1", [1])
    # Part 1
    build(p + "rr", "MatMul", [x_name, p + "k_cos"], p + "rr_t")
    build(p + "ri", "MatMul", [x_name, p + "k_sin"], p + "ri_t")
    build(p + "trr", "Transpose", [p + "rr_t"], p + "trr_t", perm=[0, 1, 3, 2])
    build(p + "tri", "Transpose", [p + "ri_t"], p + "tri_t", perm=[0, 1, 3, 2])
    build(p + "cat1", "Concat", [p + "trr_t", p + "tri_t"], p + "cat1_t", axis=3)  # [1, C, F, 2H]
    build(p + "flat1", "Reshape", [p + "cat1_t", p + "k_s_flat"], p + "flat1_t")
    # Part 2
    if use_part2_t:
        build(p + "flat1T", "Transpose", [p + "flat1_t"], p + "flat1T_t", perm=[1, 0])
        add_init(p + "k_MA_T", M_A.T)
        add_init(p + "k_MB_T", M_B.T)
        build(p + "aT", "MatMul", [p + "k_MA_T", p + "flat1T_t"], p + "aT_t")
        build(p + "bT", "MatMul", [p + "k_MB_T", p + "flat1T_t"], p + "bT_t")
        build(p + "a", "Transpose", [p + "aT_t"], p + "a_t", perm=[1, 0])
        build(p + "b", "Transpose", [p + "bT_t"], p + "b_t", perm=[1, 0])
    else:
        build(p + "a", "MatMul", [p + "flat1_t", p + "k_MA"], p + "a_t")
        build(p + "b", "MatMul", [p + "flat1_t", p + "k_MB"], p + "b_t")
    build(p + "a4", "Reshape", [p + "a_t", p + "k_s_4"], p + "a4_t")
    build(p + "b4", "Reshape", [p + "b_t", p + "k_s_4"], p + "b4_t")
    # Part 3
    build(p + "catc", "Concat", [p + "a4_t", p + "b4_t"], p + "catc_t", axis=1)
    conv_node = helper.make_node("Conv", conv_inputs, [p + "conv_t"], name=p + "conv",
                                 dilations=list(next(a.ints for a in conv.attribute if a.name == "dilations")) if any(a.name == "dilations" for a in conv.attribute) else [1, 1],
                                 strides=[1, 1], pads=[0, 0, 0, 0], group=1)
    new_nodes.append(conv_node)
    build(p + "relu", "Relu", [p + "conv_t"], p + "relu_t")
    build(p + "p", "Slice", [p + "relu_t", p + "k_sl_p", p + "k_sl_q", p + "k_ax1"], p + "p_t")
    build(p + "q", "Slice", [p + "relu_t", p + "k_sl_q", p + "k_sl_e", p + "k_ax1"], p + "q_t")
    # Part 4
    build(p + "cat2", "Concat", [p + "p_t", p + "q_t"], p + "cat2_t", axis=3)  # [1, C, F, 2H]
    build(p + "flat2", "Reshape", [p + "cat2_t", p + "k_s_flat"], p + "flat2_t")
    build(p + "e", "MatMul", [p + "flat2_t", p + "k_ME"], p + "e_t")
    build(p + "d", "MatMul", [p + "flat2_t", p + "k_MD"], p + "d_t")
    build(p + "e4", "Reshape", [p + "e_t", p + "k_s_4"], p + "e4_t")
    build(p + "d4", "Reshape", [p + "d_t", p + "k_s_4"], p + "d4_t")
    build(p + "te", "Transpose", [p + "e4_t"], p + "te_t", perm=[0, 1, 3, 2])
    build(p + "td", "Transpose", [p + "d4_t"], p + "td_t", perm=[0, 1, 3, 2])
    # Parts 5 + 6
    build(p + "y1", "MatMul", [p + "te_t", p + "k_ME6"], p + "y1_t")
    build(p + "y2", "MatMul", [p + "td_t", p + "k_MD6"], p + "y2_t")
    build(p + "y", "Sub", [p + "y1_t", p + "y2_t"], out_tensor)
    # everything from the two entry MatMuls down to the old final Transpose
    frontier, seen = [entry.output[0], sibling.output[0]], set()
    while frontier:
        t = frontier.pop()
        if t == out_tensor:
            continue  # the residual Add that consumes Y stays
        for c in cons[t]:
            if c.name in drop or c.name in {n.name for n in new_nodes}:
                continue
            drop.add(c.name)
            frontier.extend(c.output)
    drop.discard(entry.name)
    drop.discard(sibling.name)
    stats["transform"] += 1

# the two entry MatMuls are replaced as well
for entry, sibling, *_ in transforms:
    drop.update((entry.name, sibling.name))

kept = [n for n in nodes if n.name not in drop]
# drop any node that consumed a dropped tensor and is itself not reachable from an output (safety: none expected)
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
        missing = {i for n in rest for i in n.input if i and i not in produced}
        root = [(n.op_type, n.name[-22:], [i[-22:] for i in n.input if i and i not in produced]) for n in rest if any(i and i not in produced for i in n.input)]
        raise SystemExit("unresolved tensors: " + ", ".join(sorted(missing)[:8]) + " | kept nodes with missing inputs: " + str(len(root)) + " e.g. " + str(root[:4]))
    pending = rest
graph = helper.make_graph(order, model.graph.name, list(model.graph.input), list(model.graph.output),
                          initializer=[i for i in list(model.graph.initializer) + new_inits if i.name in produced])
out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-lama-ffc")
onnx.save(out, dst)
print("rewrites:", dict(stats), "nodes", len(nodes), "->", len(order))
