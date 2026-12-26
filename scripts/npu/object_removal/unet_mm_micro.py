"""NPU throughput micro-benchmark for the OSOR-SDXL UNet's MatMul shapes.

The UNet runs once per object removal on a 768^720 image (latent 96^2). Its
1821 G MACs are dominated by a handful of GEMM shapes (see osor_unet_memory.py):

    x372  [1, 576, 1280] x [1280, 1280]     x60  [1, 576, 1280] x [1280, 10240]
    x60   [1, 576, 5120] x [5120, 1280]     x10  [1, 2304, 640] x [640, 5120]
    x70   [1, 2304, 640] x [640, 640]       + batched attention and Softmax

This script builds one small ONNX per shape (several branches from the same
input, summed, so the per-Run overhead is amortised), random fp32 inputs and
numpy gold outputs. Compile with 4_omg_compile.sh (omc for X90, om for XE90),
run with micro_run_om.ps1, then feed the "Run = ..." milliseconds to
unet_mm_estimate.py for a whole-UNet compute-time estimate.

usage: unet_mm_micro.py <out_dir>
"""
import json
import os
import sys
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F = TensorProto.FLOAT


def rng_for(name):
    return np.random.default_rng(zlib.crc32(name.encode()))


def add_tree(nodes, names):
    """OMG's ONNX front end rejects Sum; fold the branches with Add nodes."""
    acc = names[0]
    for i, nm in enumerate(names[1:]):
        out = "out" if i == len(names) - 2 else f"acc{i}"
        nodes.append(helper.make_node("Add", [acc, nm], [out]))
        acc = out


def make_model(name, nodes, inputs, inits, out_shape, out_dir, macs):
    # OMG orders the model inputs by topological first use, so declare them the
    # same way (the device runner passes input files in that order).
    order = []
    for n in nodes:
        for i in n.input:
            if i in inputs and i not in order:
                order.append(i)
    assert len(order) == len(inputs), (order, list(inputs))
    graph = helper.make_graph(nodes, name, [inputs[k] for k in order],
                              [helper.make_tensor_value_info("out", F, out_shape)], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-unet-mm-micro")
    onnx.checker.check_model(model)
    onnx.save(model, os.path.join(out_dir, name + ".onnx"))
    return order


def summed(name, a_shape, w_shape, n, out_dir, meta, scale_w=0.03):
    rng = rng_for(name)
    a = rng.standard_normal(a_shape).astype(np.float32)
    nodes, inits, acc = [], [], np.zeros(a_shape[:-1] + (w_shape[1],), np.float64)
    for i in range(n):
        w = (rng.standard_normal(w_shape) * scale_w).astype(np.float32)
        nodes.append(helper.make_node("MatMul", ["a", f"w{i}"], [f"y{i}"]))
        inits.append(numpy_helper.from_array(w, f"w{i}"))
        acc += a.astype(np.float64) @ w.astype(np.float64)
    add_tree(nodes, [f"y{i}" for i in range(n)])
    inputs = {"a": helper.make_tensor_value_info("a", F, list(a_shape))}
    order = make_model(name, nodes, inputs, inits, list(acc.shape), out_dir, None)
    a.tofile(os.path.join(out_dir, f"{name}.in0.bin"))
    acc.astype(np.float32).tofile(os.path.join(out_dir, f"{name}.gold0.bin"))
    meta[name] = {"branches": n, "macs_per_branch": int(np.prod(a_shape) * w_shape[1]), "kind": "matmul"}
    return order


def attention(name, heads, t, d, n, out_dir, meta):
    rng = rng_for(name)
    nodes, inputs, golds = [], {}, []
    names = []
    scale = 0.3
    for i in range(n):
        q, k, v = ((rng.standard_normal((1, heads, t, d)) * scale).astype(np.float32) for _ in range(3))
        for nm, arr in ((f"q{i}", q), (f"k{i}", k), (f"v{i}", v)):
            inputs[nm] = helper.make_tensor_value_info(nm, F, list(arr.shape))
            arr.tofile(os.path.join(out_dir, f"{name}.in{nm}.bin"))
        nodes.append(helper.make_node("Transpose", [f"k{i}"], [f"kt{i}"], perm=[0, 1, 3, 2]))
        nodes.append(helper.make_node("MatMul", [f"q{i}", f"kt{i}"], [f"s{i}"]))
        nodes.append(helper.make_node("Softmax", [f"s{i}"], [f"p{i}"], axis=-1))
        nodes.append(helper.make_node("MatMul", [f"p{i}", f"v{i}"], [f"o{i}"]))
        names.append(f"o{i}")
        s = np.einsum("bhqd,bhkd->bhqk", q.astype(np.float64), k.astype(np.float64))
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        golds.append(np.einsum("bhqk,bhkd->bhqd", p, v.astype(np.float64)))
    add_tree(nodes, names)
    inits = []
    order = make_model(name, nodes, inputs, inits, [1, heads, t, d], out_dir, None)
    # runner wants <name>.in<k>.bin; write them in first-use order
    for idx, nm in enumerate(order):
        os.replace(os.path.join(out_dir, f"{name}.in{nm}.bin"), os.path.join(out_dir, f"{name}.in{idx}.bin"))
    np.sum(golds, axis=0).astype(np.float32).tofile(os.path.join(out_dir, f"{name}.gold0.bin"))
    meta[name] = {"branches": n, "macs_per_branch": 2 * heads * t * t * d, "kind": "attention",
                  "softmax_elems": heads * t * t}
    return order


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    meta = {}
    # 1280-channel blocks (T = 576): 60 of them
    summed("u_small", (1, 576, 1280), (1280, 1280), 8, out, meta)
    summed("u_proj", (1, 576, 1280), (1280, 10240), 4, out, meta)
    summed("u_ff", (1, 576, 5120), (5120, 1280), 4, out, meta)
    # 640-channel blocks (T = 2304): 10 of them
    summed("u_640p", (1, 2304, 640), (640, 5120), 4, out, meta)
    summed("u_640s", (1, 2304, 640), (640, 640), 8, out, meta)
    # attention cores: QK^T -> Softmax -> PV
    attention("u_attn1280", 20, 576, 64, 4, out, meta)
    attention("u_attn640", 10, 2304, 64, 2, out, meta)
    with open(os.path.join(out, "unet_mm_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print("wrote", len(meta), "micro models to", out)
    for k, v in meta.items():
        print(f"  {k:11s} {v['kind']:9s} branches {v['branches']}  MACs/branch {v['macs_per_branch'] / 1e9:.3f} G")


if __name__ == "__main__":
    main()
