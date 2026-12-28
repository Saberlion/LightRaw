"""Drop the 8x8 block transposes of the Shake Reduction FFN and attention blocks by
reordering the weights of the token matmuls instead.

FFTformer cuts every feature map into 8x8 blocks and applies the same 64 -> k -> 64
linear maps to every block (FFN: one pair of matmuls; attention: a real and an
imaginary pair, combined elementwise).  The export feeds the 64 block positions
in (y, x) order, which needs a transpose of millions of [8,8] matrices:

    [B,d,8,W] -T(0,1,3,2)-> [B,d,W,8] -reshape-> [N,8,8] -T(0,2,1)-> [N,8,8]
    -reshape-> [B,M,64] -MatMul(fwd [64,k]) ... elementwise ... MatMul(inv [k,64]) ...
    -reshape-> [B,d,d,64] -T(0,1,3,2)-> [B,d,64,d] -reshape-> [N,8,d] -T(0,2,1)->
    -reshape-> [1,C,H,W]

On XE90 those two small transposes run on the single-row permute kernel (97 ms
and 18 ms per level-1 FFN block; 64.8% of the whole model was such permutes).
The position order only decides which row of a [64,k] weight (and which column of
a [k,64] weight) multiplies which block position, so the same values come out of:

    [B,d,8,W] -T(0,1,3,2)-> [B,d,W,8] -reshape-> [B,M,64]        (token = (x, y))
    ... the same matmuls, every [64,k] weight's rows and [k,64] weight's columns
        reordered by (y,x) -> (x,y) ...
    -reshape-> [B,d,8d,8] -T(0,1,3,2)-> [B,d,8,8d] -reshape-> [1,C,H,W]

usage: 5_ffn_block_transpose.py <src.onnx> <dst.onnx> [--check <input.f32>]
"""
import argparse
import collections

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

T0132, T021 = [0, 1, 3, 2], [0, 2, 1]
ORDER = np.array([y * 8 + x for x in range(8) for y in range(8)])  # new index -> old index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--check", help="optional f32 input for an ORT equivalence check")
    args = ap.parse_args()

    model = shape_inference.infer_shapes(onnx.load(args.src), check_type=False, strict_mode=False)
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    producers = {o: n for n in g.node for o in n.output}
    consumers = collections.defaultdict(list)
    for n in g.node:
        for x in n.input:
            consumers[x].append(n)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in g.value_info}
    order_of = {n.name: i for i, n in enumerate(g.node)}

    def perm_of(n):
        for a in n.attribute:
            if a.name == "perm":
                return [int(v) for v in a.ints] if len(a.ints) else [int(a.i)]
        return list(range(len(shapes.get(n.input[0], []))))

    def one_consumer(node):
        cs = consumers[node.output[0]]
        return cs[0] if len(cs) == 1 else None

    drop = set()
    permuted = set()
    rewritten = 0
    for t2 in list(g.node):
        if t2.op_type != "Transpose" or perm_of(t2) != T021:
            continue
        shape = shapes.get(t2.input[0], [])
        if len(shape) != 3 or shape[1:] != [8, 8]:
            continue
        r1 = producers.get(t2.input[0])
        r2 = one_consumer(t2)
        t1 = producers.get(r1.input[0]) if r1 is not None and r1.op_type == "Reshape" else None
        if (r2 is None or r2.op_type != "Reshape" or t1 is None or t1.op_type != "Transpose"
                or perm_of(t1) != T0132 or one_consumer(r1) is not t2
                or shapes.get(r2.output[0], [0])[-1] != 64):
            continue
        # Find the reshape that hands the 64-wide tokens to the way back: the tokens
        # may feed several matmuls (real and imaginary branches), so search by node
        # order instead of following a single consumer chain.
        r3 = t3 = r4 = t4 = r5 = None
        for nxt in g.node[order_of[r2.name] + 1: order_of[r2.name] + 40]:
            cand_t3 = one_consumer(nxt) if nxt.op_type == "Reshape" and shapes.get(nxt.input[0], [0])[-1] == 64 else None
            if cand_t3 is not None and cand_t3.op_type == "Transpose" and perm_of(cand_t3) == T0132:
                cand_r4 = one_consumer(cand_t3)
                cand_t4 = one_consumer(cand_r4) if cand_r4 is not None and cand_r4.op_type == "Reshape" else None
                cand_r5 = one_consumer(cand_t4) if cand_t4 is not None and cand_t4.op_type == "Transpose" and perm_of(cand_t4) == T021 else None
                if cand_r5 is not None and cand_r5.op_type == "Reshape":
                    r3, t3, r4, t4, r5 = nxt, cand_t3, cand_r4, cand_t4, cand_r5
                break
        if r5 is None:
            continue
        # A block whose way back was already rewritten by its sibling token
        # stream carries the [B,d,8d,8] shape; recover [B,d,d,64] from it.
        live_inits = {i.name: i for i in g.initializer}
        if r3.input[1] in live_inits:
            r3_dims = [int(v) for v in numpy_helper.to_array(live_inits[r3.input[1]]).reshape(-1)]
            if r3.input[1].endswith("_xy_shape"):
                r3_dims = [r3_dims[0], r3_dims[1], r3_dims[2] // 8, 64]
        else:
            r3_dims = None
        if r3_dims is None or len(r3_dims) != 4 or r3_dims[3] != 64:
            print(f"skip {t2.name}: return reshape {r3_dims}")
            continue

        # Every token matmul of the block: [64,k] weights get reordered rows, [k,64] columns.
        lo, hi = order_of[r1.name], order_of[r5.name]
        touched = 0
        for nd in g.node[lo:hi + 1]:
            if nd.op_type != "MatMul":
                continue
            for i, x in enumerate(nd.input):
                if x not in inits or x in permuted:
                    continue
                dims = list(inits[x].dims)
                if len(dims) == 2 and dims[0] == 64:
                    w = numpy_helper.to_array(inits[x]).astype(np.float32)
                    inits[x].CopyFrom(numpy_helper.from_array(w[ORDER], x))
                    permuted.add(x)
                    touched += 1
                elif len(dims) == 2 and dims[1] == 64:
                    w = numpy_helper.to_array(inits[x]).astype(np.float32)
                    inits[x].CopyFrom(numpy_helper.from_array(w[:, ORDER], x))
                    permuted.add(x)
                    touched += 1
        if not touched and not any(x in permuted for nd in g.node[lo:hi + 1] if nd.op_type == "MatMul" for x in nd.input):
            print(f"skip {t2.name}: no token matmul weights in the block")
            continue

        # forward: T1 -> R1 with the token shape; R2 and T2 go away
        r1.input[0] = t1.output[0]
        r1.input[1] = r2.input[1]
        for nd in g.node:
            for i, x in enumerate(nd.input):
                if x == r2.output[0] and nd is not t2:
                    nd.input[i] = r1.output[0]
        # back: tokens -> R3 as [B,d,8d,8] -> T3 -> R5; R4 and T4 go away
        new_shape = np.array([r3_dims[0], r3_dims[1], r3_dims[2] * 8, 8], np.int64)
        xy_name = r3.name + "_xy_shape"
        if xy_name not in live_inits:
            g.initializer.append(numpy_helper.from_array(new_shape, xy_name))
        r3.input[1] = xy_name
        r5.input[0] = t3.output[0]
        drop.update({t2.name, r2.name, r4.name, t4.name})
        rewritten += 1

    nodes = [n for n in g.node if n.name not in drop]
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, args.dst)
    print(f"rewrote {rewritten} blocks ({len(drop)} nodes dropped)")

    if args.check:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        x = np.fromfile(args.check, dtype="<f4").reshape(1, 3, 384, 384)
        a = ort.InferenceSession(args.src, providers=["CPUExecutionProvider"])
        b = ort.InferenceSession(args.dst, providers=["CPUExecutionProvider"])
        ya = a.run(None, {a.get_inputs()[0].name: x})[0].astype(np.float64)
        yb = b.run(None, {b.get_inputs()[0].name: x})[0].astype(np.float64)
        cos = float(ya.ravel() @ yb.ravel() / (np.linalg.norm(ya) * np.linalg.norm(yb)))
        print(f"ORT: cos {cos:.8f} maxdiff {np.abs(ya - yb).max():.6f} meandiff {np.abs(ya - yb).mean():.7f}")


if __name__ == "__main__":
    main()
