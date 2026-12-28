"""Drop the 8x8 block transposes of the Shake Reduction FFN by reordering its weights.

Each FFN block of FFTformer cuts the feature map into 8x8 blocks and applies the
same 64->80->64 linear map to every block:

    [B,48,8,W] -T(0,1,3,2)-> [B,48,W,8] -reshape-> [N,8,8] -T(1,2)-> [N,8,8]
    -reshape-> [B,M,64] -MatMul(fwd80 [64,80])-> -Mul(gain)-> -MatMul(inv80 [80,64])-> ...
    -reshape-> [B,48,48,64] -T(0,1,3,2)-> [B,48,64,48] -reshape-> [N,8,48] -T(1,2)-> ...
    -reshape-> [1,C,H,W]

The `T(1,2)` on [N,8,8] (5.3 million 8x8 matrices at the first level) runs on the
device's single-row permute kernel and is the slowest kernel of the model (97 ms
per block at level 1, 64.8% of the whole run is such permutes).  The token order
only decides which row of `fwd80` (and column of `inv80`) multiplies which of the
64 block positions, so the same values come out of:

    [B,48,8,W] -T(0,1,3,2)-> [B,48,W,8] -reshape-> [B,M,64]      (token = (x, y))
    ... same MatMuls with fwd80 rows / inv80 columns reordered ...
    -reshape-> [B,48,8W,8] -T(0,1,3,2)-> [B,48,8,8W] -reshape-> [1,C,H,W]

Both small transposes disappear; the two remaining permutes have long rows and
run on the fast kernel.

usage: 5_ffn_block_transpose.py <src.onnx> <dst.onnx> [--check <input.f32>]
"""
import argparse
import collections

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

T0132, T021 = [0, 1, 3, 2], [0, 2, 1]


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
    const = lambda name: [int(v) for v in numpy_helper.to_array(inits[name]).reshape(-1)] if name in inits else None  # noqa: E731
    def perm_of(n):
        for a in n.attribute:
            if a.name == "perm":
                return [int(v) for v in a.ints] if len(a.ints) else [int(a.i)]
        if len(n.input) > 1 and n.input[1] in inits:
            return [int(v) for v in numpy_helper.to_array(inits[n.input[1]]).reshape(-1)]
        return list(range(len(shapes.get(n.input[0], []))))

    drop = set()
    rewritten = 0
    for t2 in list(g.node):
        if t2.op_type != "Transpose" or perm_of(t2) != T021:
            continue
        r1 = producers.get(t2.input[0])
        r2 = consumers[t2.output[0]][0] if len(consumers[t2.output[0]]) == 1 else None
        t1 = producers.get(r1.input[0]) if r1 is not None and r1.op_type == "Reshape" else None
        if (r2 is None or r2.op_type != "Reshape" or t1 is None or t1.op_type != "Transpose"
                or perm_of(t1) != T0132 or len(consumers[r1.output[0]]) != 1):
            continue
        mm_fwd = consumers[r2.output[0]][0] if len(consumers[r2.output[0]]) == 1 else None
        if mm_fwd is None or mm_fwd.op_type != "MatMul" or shapes.get(t2.input[0]) != shapes.get(t2.output[0]):
            continue
        fwd_name = mm_fwd.input[1] if mm_fwd.input[0] == r2.output[0] else mm_fwd.input[0]
        if fwd_name not in inits or list(inits[fwd_name].dims) != [64, 80]:
            continue
        # gain Mul -> inv MatMul
        mul = consumers[mm_fwd.output[0]][0] if len(consumers[mm_fwd.output[0]]) == 1 else None
        mm_inv = consumers[mul.output[0]][0] if mul is not None and mul.op_type == "Mul" and len(consumers[mul.output[0]]) == 1 else None
        if mm_inv is None or mm_inv.op_type != "MatMul":
            continue
        inv_name = mm_inv.input[1] if mm_inv.input[0] == mul.output[0] else mm_inv.input[0]
        if inv_name not in inits or list(inits[inv_name].dims) != [80, 64]:
            continue
        tail = consumers[mm_inv.output[0]][0] if len(consumers[mm_inv.output[0]]) == 1 else None
        if tail is not None and tail.op_type == "Mul":  # the scalar gain rewritten by 1_fix.py
            tail = consumers[tail.output[0]][0] if len(consumers[tail.output[0]]) == 1 else None
        r3 = tail
        r3 = tail if tail is not None and tail.op_type == "Reshape" else None
        t3 = consumers[r3.output[0]][0] if r3 is not None and len(consumers[r3.output[0]]) == 1 else None
        r4 = consumers[t3.output[0]][0] if t3 is not None and t3.op_type == "Transpose" and perm_of(t3) == T0132 and len(consumers[t3.output[0]]) == 1 else None
        t4 = consumers[r4.output[0]][0] if r4 is not None and r4.op_type == "Reshape" and len(consumers[r4.output[0]]) == 1 else None
        r5 = consumers[t4.output[0]][0] if t4 is not None and t4.op_type == "Transpose" and perm_of(t4) == T021 and len(consumers[t4.output[0]]) == 1 else None
        if r5 is None or r5.op_type != "Reshape":
            continue

        r3_dims = const(r3.input[1])
        if r3_dims is None or len(r3_dims) != 4 or r3_dims[3] != 64 or r3_dims[2] % 8:
            print(f"skip {t2.name}: return reshape {r3_dims}")
            continue
        # (y, x) -> (x, y): row y*8+x of fwd80 becomes row x*8+y, same for inv80 columns.
        order = np.array([y * 8 + x for x in range(8) for y in range(8)])
        fwd = numpy_helper.to_array(inits[fwd_name]).astype(np.float32)
        inv = numpy_helper.to_array(inits[inv_name]).astype(np.float32)
        inits[fwd_name].CopyFrom(numpy_helper.from_array(fwd[order], fwd_name))
        inits[inv_name].CopyFrom(numpy_helper.from_array(inv[:, order], inv_name))
        # forward: T1 -> R1 with the MatMul's shape; R2 and T2 go away
        r1.input[0] = t1.output[0]
        r1.input[1] = r2.input[1]
        mm_fwd.input[:] = [r1.output[0] if x == r2.output[0] else x for x in mm_fwd.input]
        # back: MatMul -> R3 as [B,d1,8*d2,8] -> T3 -> R5; R4 and T4 go away
        g.initializer.append(numpy_helper.from_array(np.array([r3_dims[0], r3_dims[1], r3_dims[2] * 8, 8], np.int64), r3.name + "_xy_shape"))
        r3.input[1] = r3.name + "_xy_shape"
        r5.input[0] = t3.output[0]
        drop.update({t2.name, r2.name, r4.name, t4.name})
        rewritten += 1

    nodes = [n for n in g.node if n.name not in drop]
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, args.dst)
    print(f"rewrote {rewritten} FFN blocks, dropped {len(drop)} nodes")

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
