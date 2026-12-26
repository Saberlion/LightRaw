"""Fold the 792 DequantizeLinear nodes of the OSOR-SDXL q8 UNet into real weights.

The exported UNet keeps its q8 weights as int8 initializers + per-channel fp16
scales + DequantizeLinear (axis 0 for Conv/linear weights, axis 1 for the
transposed MatMul/Gemm weights, per the axis histogram).  OMG's ONNX frontend
does not support DequantizeLinear, so the weights have to be materialised before
compilation.

usage: osor_unet_fold_q8.py <in.onnx> <out.onnx> [--dtype fp16|fp32]
"""
import argparse
import collections
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    args = ap.parse_args()

    model = onnx.load(args.src, load_external_data=True)
    g = model.graph
    inits = {i.name: i for i in g.initializer}

    dq_nodes = [n for n in g.node if n.op_type == "DequantizeLinear"]
    print("DQ nodes:", len(dq_nodes))

    new_inits = []
    drop = set()
    stats = collections.Counter()
    total_bytes = 0
    for n in dq_nodes:
        w = inits[n.input[0]]
        s = inits[n.input[1]]
        assert w.data_type == TensorProto.INT8, (n.name, w.data_type)
        assert s.data_type == TensorProto.FLOAT16, (n.name, s.data_type)
        q = numpy_helper.to_array(w)  # int8
        sc = numpy_helper.to_array(s).astype(np.float32)  # [C]
        axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
        if axis < 0:
            axis += q.ndim
        shape = [1] * q.ndim
        shape[axis] = -1
        f = q.astype(np.float32) * sc.reshape(shape)
        out = f.astype(np.float16 if args.dtype == "fp16" else np.float32)
        out_name = n.output[0]
        new_inits.append(numpy_helper.from_array(out, out_name))
        drop.update(i for i in n.input if i in inits)
        # release the int8 weight + scale as soon as they have been folded: the
        # whole model (2.6 GB) plus the folded weights (4.9 GB) do not fit in
        # RAM together with a copy
        w.raw_data = b""
        s.raw_data = b""
        stats[axis] += 1
        total_bytes += out.nbytes

    # drop the DQ nodes and the int8/scale initializers
    keep_nodes = [n for n in g.node if n.op_type != "DequantizeLinear"]
    del g.node[:]
    g.node.extend(keep_nodes)
    keep_inits = [i for i in g.initializer if i.name not in drop]
    del g.initializer[:]
    g.initializer.extend(keep_inits + new_inits)

    # the graph is an fp16 graph with fp32 entry/exit Casts; leave them as is
    model.graph.ClearField("value_info")
    loc = os.path.basename(args.dst) + ".data"
    onnx.save_model(model, args.dst, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=loc, size_threshold=1024)
    print(f"folded {len(dq_nodes)} DQ -> {args.dtype} weights, {total_bytes/2**30:.2f} GiB, "
          f"axes {dict(stats)}; wrote {args.dst} (+ {loc}, {os.path.getsize(args.dst)/1e6:.1f} MB graph)")


if __name__ == "__main__":
    main()
