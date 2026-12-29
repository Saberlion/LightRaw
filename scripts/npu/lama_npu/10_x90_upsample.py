"""X90: the phase interleave that `4_x90_convtranspose.py` builds for the three
stride-2 ConvTranspose layers is the largest remaining cost of LaMa on the X90
NPU.  Its column interleave is a Concat on one-element fragments
([C,H,W,1] + [C,H,W,1] -> [C,H,W,2], kernel `executor_concat_w_5d`) and takes
217 + 205 ms at 768^2, 99 + 98 ms at 384^2 and 47 + 46 ms at 192^2: 711 ms of
a 1628 ms run (2026-12-29 per-kernel profile).

Two equivalent rebuilds exist; the products are the same nine per output
block, only their summation order changes (mask-region PSNR against the fp32
reference is not lower than before, see README):

`matmul` (used by build_x90.sh): ConvTranspose(k=3, s=2, pads=1,
output_padding=1) is a stride-1 Conv with the flipped kernel on the
zero-inserted input (row 2i / column 2j hold x[i, j], the others are zero).
The column zero-insertion is one MatMul with a 0/1 matrix on the last axis
([N,C,H,W] x E [W, 2W], E[i, 2i] = 1: each output element is one input element
times 1.0), a zero row only meets the middle kernel row, so the even and odd
output rows are two small convs on that tensor, interleaved by a row Concat:

    even rows   kernel row  [W[1,2] W[1,1] W[1,0]]                   (1 x 3)
    odd rows    kernel rows [W[2,2] W[2,1] W[2,0]] acting on x row i,
                           [W[0,2] W[0,1] W[0,0]] acting on x row i+1  (2 x 3)

padded 1 at the start and 1 at the end (the MatMul already appends the final
zero column).  Standalone on X90 at the 768^2 site: 61 ms (the step-4
structure: 458-476 ms).  Its Reshape nodes make the device compiler run most
of the graph in its plain (ND) layout, where the reflect-pad Concats of step 8
are about 15 times slower (19 ms instead of 1.3 ms) -- which is why it is
combined with step 9 (pad Concats as MatMuls): 901 ms for the whole model.
A 5-D row interleave does not run on the X90.

`d2s`: the four phase convs are kept and everything after them is replaced by
a channel Concat and one DepthToSpace (DCR, blocksize 2).  DepthToSpace is not
in the X90 NPU store: it runs on the CPU as three sub-models (about 277 ms of
a 1066 ms run, bit-identical output to the step-4 structure).

usage: 10_x90_upsample.py <in.onnx (output of step 4)> <out.onnx> [matmul|d2s]"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "matmul"
m = onnx.load(src)
g = m.graph
inits = {i.name: i for i in g.initializer}
by_name = {n.name: n for n in g.node}
inf = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(inf.graph.value_info) + list(inf.graph.input)}
tags = sorted({n.name.split("_")[1] for n in g.node if n.op_type == "Conv" and n.name.startswith("x90ct_")}, key=int)
new_nodes, new_inits = [], []
for k in tags:
    tag = "x90ct_" + k
    conv = {s: by_name[f"{tag}_conv{s}"] for s in ("00", "01", "10", "11")}
    out = by_name[tag + "_outreshape"].output[0]
    t = tag + "_up_"
    if mode == "d2s":
        # DCR: the channel index is (row phase * 2 + column phase) * C + c
        new_nodes += [
            helper.make_node("Concat", [conv[s].output[0] for s in ("00", "01", "10", "11")], [t + "cat"], name=t + "cat", axis=1),
            helper.make_node("DepthToSpace", [t + "cat"], [out], name=t + "d2s", blocksize=2, mode="DCR"),
        ]
        continue
    x = conv["00"].input[0]
    bias = list(conv["00"].input[2:])
    kw = {s: numpy_helper.to_array(inits[n.input[1]]) for s, n in conv.items()}  # [Cout, Cin, kh, kw]
    Cout, Cin = kw["00"].shape[:2]
    W = np.zeros((Cin, Cout, 3, 3), np.float32)  # the ConvTranspose kernel [Cin, Cout, 3, 3]
    W[:, :, 1, 1] = kw["00"][:, :, 0, 0].T
    W[:, :, 1, 2] = kw["01"][:, :, 0, 0].T
    W[:, :, 1, 0] = kw["01"][:, :, 0, 1].T
    W[:, :, 2, 1] = kw["10"][:, :, 0, 0].T
    W[:, :, 0, 1] = kw["10"][:, :, 1, 0].T
    W[:, :, 2, 2] = kw["11"][:, :, 0, 0].T
    W[:, :, 2, 0] = kw["11"][:, :, 0, 1].T
    W[:, :, 0, 2] = kw["11"][:, :, 1, 0].T
    W[:, :, 0, 0] = kw["11"][:, :, 1, 1].T

    def flipped(dy):  # kernel row W[dy, :] flipped left-right, as [Cout, Cin, 3]
        return W[:, :, dy, ::-1].transpose(1, 0, 2)

    N, _, H, Wd = shapes[x]
    E = np.zeros((Wd, 2 * Wd), np.float32)
    E[np.arange(Wd), 2 * np.arange(Wd)] = 1.0

    def init(name, arr):
        new_inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name))

    def shape_init(suffix, sh):
        init(t + suffix, np.array(sh, np.int64))
        return t + suffix

    init(t + "e", E)
    init(t + "we", flipped(1)[:, :, None, :])  # [Cout, Cin, 1, 3]
    init(t + "wo", np.stack([flipped(2), flipped(0)], axis=2))  # [Cout, Cin, 2, 3]
    new_nodes += [
        helper.make_node("MatMul", [x, t + "e"], [t + "xw"], name=t + "xw"),
        helper.make_node("Conv", [t + "xw", t + "we"] + bias, [t + "even"], name=t + "even", pads=[0, 1, 0, 1]),
        helper.make_node("Conv", [t + "xw", t + "wo"] + bias, [t + "odd"], name=t + "odd", pads=[0, 1, 1, 1]),
        helper.make_node("Reshape", [t + "even", shape_init("s2", [N * Cout * H, 1, 2 * Wd])], [t + "even_r"], name=t + "even_r"),
        helper.make_node("Reshape", [t + "odd", t + "s2"], [t + "odd_r"], name=t + "odd_r"),
        helper.make_node("Concat", [t + "even_r", t + "odd_r"], [t + "rows"], name=t + "rows", axis=2),
        helper.make_node("Reshape", [t + "rows", shape_init("s3", [N, Cout, 2 * H, 2 * Wd])], [out], name=t + "out"),
    ]

keep_conv = {n.name for n in g.node if n.op_type == "Conv" and n.name.startswith("x90ct_")}
first = min(i for i, n in enumerate(g.node) if n.name.startswith("x90ct_") and n.name not in keep_conv)
keep = [n for n in g.node if not (n.name.startswith("x90ct_") and n.name not in keep_conv)]
before = sum(1 for n in g.node[:first] if n in keep)
g.ClearField("node")
g.node.extend(keep[:before] + new_nodes + keep[before:])
keep_init = [i for i in g.initializer if not i.name.startswith("x90ct_") or i.name in {c.input[1] for n in keep for c in [n] if n.op_type and n.name in keep_conv}]
del g.initializer[:]
g.initializer.extend(keep_init + new_inits)
del g.value_info[:]
onnx.save(m, dst)
print(f"rebuilt {len(tags)} stride-2 upsamples ({mode}); nodes now {len(g.node)}")
