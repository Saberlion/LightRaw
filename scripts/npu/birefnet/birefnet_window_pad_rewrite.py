"""Move BiRefNet's Swin window padding from BHWC to NCHW before compiling for the NPU.

The backbone pads every stage to a multiple of the 7x7 attention window
(256->259, 128->133, 64->70, 32->35, H and W alike) with a constant-zero Pad on a
[B, H, W, C] tensor.  On X90 the compiler maps that Pad to
`executor_pad_dcache_fp16`, the slowest kernel of phase_0: 24 calls, 698.6 ms of a
1364 ms run (measured 2026-12-28 with `OM_PROFILE_DIR`).  The same pad applied to
the channel-first tensor is compiled to a fast kernel and the two transposes are
fused into their neighbours:

    x [B,H,W,C] -> Transpose(0,3,1,2) -> Pad(H/W, zeros) -> Transpose(0,2,3,1)

The tensor that leaves the pair is bit-identical: all 21 outputs of the rewritten
phase_0 equal the reference boundary tensors, and phase_0 runs in 720-729 ms
instead of 1351-1364 ms.  Rewrites that keep the BHWC layout do not help (the
compiler folds constant zeros, run-time `x*0` blocks and split pads back into the
same kernel).

usage: birefnet_window_pad_rewrite.py <src.onnx> <dst.onnx> [--check <input.f32>]
"""
import argparse
import collections

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

ZERO = "window_pad_zero_f32"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--check", help="optional f32 input file for an ORT equivalence check")
    ap.add_argument("--name-prefix", default="/bb/", help="only rewrite Pad nodes below this prefix")
    args = ap.parse_args()

    model = shape_inference.infer_shapes(onnx.load(args.src), check_type=False, strict_mode=False)
    g = model.graph
    initializers = {i.name: i for i in g.initializer}
    producers = {o: n for n in g.node for o in n.output}
    node_outputs = collections.Counter(o for n in g.node for o in n.output)

    def const(name):
        if name in initializers:
            return numpy_helper.to_array(initializers[name])
        producer = producers.get(name)
        if producer is not None and producer.op_type == "Constant":
            return numpy_helper.to_array(next(a.t for a in producer.attribute if a.name == "value"))
        return None

    if ZERO not in initializers:
        g.initializer.append(numpy_helper.from_array(np.zeros((), np.float32), ZERO))

    new_nodes = []
    rewritten = 0
    for n in g.node:
        if n.op_type != "Pad" or not n.name.startswith(args.name_prefix):
            new_nodes.append(n)
            continue
        pads_src = const(n.input[1]) if len(n.input) > 1 else None
        value = const(n.input[2]) if len(n.input) > 2 and n.input[2] else np.zeros((), np.float32)
        mode = next((a.s.decode() for a in n.attribute if a.name == "mode"), "constant")
        pads = [int(v) for v in pads_src.reshape(-1)] if pads_src is not None else None
        if (pads is None or len(pads) != 8 or value is None or mode != "constant"
                or float(value.reshape(-1)[0]) != 0.0):
            print(f"skip {n.name}: not a constant-zero 4-D pad")
            new_nodes.append(n)
            continue
        begin, end = pads[:4], pads[4:]
        if (begin != [0, 0, 0, 0] or end[0] != 0 or end[3] != 0
                or end[1] < 0 or end[2] < 0 or node_outputs[n.output[0]] != 1):
            print(f"skip {n.name}: unsupported pads {pads} or shared output")
            new_nodes.append(n)
            continue
        x, out = n.input[0], n.output[0]
        nchw = out + "_window_pad_nchw"
        padded = out + "_window_pad_nchw_padded"
        pads_name = out + "_window_pad_pads"
        g.initializer.append(numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, end[1], end[2]], np.int64), pads_name))
        new_nodes.extend([
            helper.make_node("Transpose", [x], [nchw], perm=[0, 3, 1, 2], name=n.name + "_to_nchw"),
            helper.make_node("Pad", [nchw, pads_name, ZERO], [padded], mode="constant", name=n.name + "_pad_nchw"),
            helper.make_node("Transpose", [padded], [out], perm=[0, 2, 3, 1], name=n.name + "_to_bhwc"),
        ])
        rewritten += 1

    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    out = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
    onnx.checker.check_model(out)
    onnx.save(out, args.dst)
    print(f"rewrote {rewritten} window pads to NCHW")

    if args.check:
        import onnxruntime as ort
        x = np.fromfile(args.check, dtype="<f4").reshape(1, 3, 1024, 1024)
        ort.set_default_logger_severity(3)
        a = ort.InferenceSession(args.src, providers=["CPUExecutionProvider"])
        b = ort.InferenceSession(args.dst, providers=["CPUExecutionProvider"])
        ra = a.run(None, {a.get_inputs()[0].name: x})
        rb = b.run(None, {b.get_inputs()[0].name: x})
        worst = max(float(np.max(np.abs(ya.astype(np.float64) - yb.astype(np.float64)))) for ya, yb in zip(ra, rb))
        print(f"ORT {len(ra)} outputs, worst maxdiff {worst}")
        if worst != 0.0:
            raise SystemExit("window pad rewrite is not exact")


if __name__ == "__main__":
    main()
