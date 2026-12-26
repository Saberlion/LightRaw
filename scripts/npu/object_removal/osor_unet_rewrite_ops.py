"""OMG-facing rewrites of the DQ-folded OSOR-SDXL UNet.

After folding DequantizeLinear (osor_unet_fold_q8.py) the OMG compile found three
blockers on the X90 (omc) route:

  * GemmD unsupported (2 nodes, the time/add embedding Gemm) -> "check ir model
    compatibility failed": Gemm with transB=1 + bias + fp16 becomes GemmD, which
    no NPUCL store accepts.  Rewrite Gemm -> MatMul(transposed weight) + Add(bias).
  * BatchMatMul unsupported for the 140 cross-attention K/V projections
    MatMul(pe[1,77,2048], W): `pe` is a constant initializer, and the cube
    support check rejects a Batched MatMul whose A operand is a constant.
    Promote `pe` to a graph input (it must be fed at runtime).
  * Erf unsupported (70 GELU nodes).

Options let each rewrite be applied separately so the compile log shows the
effect of one change at a time.  The model keeps its external weight file: the
script loads without the weights (so it does not copy 5 GB) and writes new
initializers inline (the transposed Gemm weights are ~50 MB fp16).

usage: osor_unet_rewrite_ops.py in.onnx out.onnx [--gemm] [--pe-input] [--erf tanh|none]
"""
import argparse
import math
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
BASE_DIR = "."


def rewrite_gemm(g):
    inits = {i.name: i for i in g.initializer}
    new_inits = []
    count = 0
    out_nodes = []
    taken = {t for n in g.node for t in list(n.input) + list(n.output)}
    for n in g.node:
        if n.op_type != "Gemm":
            out_nodes.append(n)
            continue
        attrs = {a.name: (a.f if a.type == onnx.AttributeProto.FLOAT else a.i) for a in n.attribute}
        assert attrs.get("transA", 0) == 0, n.name
        assert attrs.get("transB", 1) == 1, n.name
        assert abs(attrs.get("alpha", 1.0) - 1.0) < 1e-9 and abs(attrs.get("beta", 1.0) - 1.0) < 1e-9, n.name
        bname = n.input[1]
        bw = numpy_helper.to_array(inits[bname], base_dir=BASE_DIR).astype(np.float16)
        wt = np.ascontiguousarray(bw.T)
        wn = n.name + "_wT"
        assert wn not in inits and wn not in taken
        new_inits.append(numpy_helper.from_array(wt, wn))
        mm_out = n.name + "_mm"
        assert mm_out not in taken
        out_nodes.append(helper.make_node("MatMul", [n.input[0], wn], [mm_out], name=n.name + "_mm"))
        if len(n.input) > 2 and n.input[2]:
            out_nodes.append(helper.make_node("Add", [mm_out, n.input[2]], [n.output[0]], name=n.name + "_bias"))
        else:
            # rename MatMul output to the original name instead
            out_nodes[-1].output[0] = n.output[0]
        count += 1
    del g.node[:]
    g.node.extend(out_nodes)
    g.initializer.extend(new_inits)
    print(f"rewrote {count} Gemm -> MatMul + Add")
    return count


def promote_const_input(g, names):
    """OMG's cube support check rejects a batched MatMul whose A operand is a
    constant initializer (CheckBatchMatMulCubeSupport failed).  Turn those
    constants into graph inputs (fed by the caller at runtime)."""
    inits = {init.name: init for init in g.initializer}
    done = []
    for name in names:
        if name not in inits:
            print("not an initializer, skip:", name)
            continue
        init = inits[name]
        g.input.append(helper.make_tensor_value_info(name, init.data_type, list(init.dims)))
        idx = next(k for k, i in enumerate(g.initializer) if i.name == name)
        del g.initializer[idx]
        done.append((name, list(init.dims), init.data_type))
        print("promoted to graph input:", name, list(init.dims), "dtype", init.data_type)
    return len(done)


def rewrite_erf(g):
    """Replace the exact-erf GELU subgraph with the tanh GELU (Erf is not in the
    npucl store; Tanh/Mul/Add are, checked with act_micro models).

    pattern, identical for all 70 (verified):
        x -> Div(x, sqrt2) -> Erf -> Add(+1) -> Mul(0.5) -> Mul(x) -> gelu-out
    replaced by:
        g = 0.5 * x * (1 + tanh(0.79788456 * x * (1 + 0.044715 * x^2)))
    max |tanh-GELU - erf-GELU| = 4.7e-4 (float64; see the printout).
    """
    nodes = list(g.node)
    inits = {i.name: i for i in g.initializer}
    prod = {}
    for n in nodes:
        for o in n.output:
            prod[o] = n
    cons = {}
    for n in nodes:
        for i in n.input:
            cons.setdefault(i, []).append(n)

    shared = {
        "gelu_c2": np.array(0.044715, np.float16),
        "gelu_k": np.array(0.79788456, np.float16),
        "gelu_one": np.array(1.0, np.float16),
        "gelu_half": np.array(0.5, np.float16),
    }
    for k, v in shared.items():
        if k not in inits:
            g.initializer.append(numpy_helper.from_array(v, k))
    inits = {i.name: i for i in g.initializer}

    skip = set()          # node names that are replaced
    start_at = {}         # div node name -> replacement node list
    count = 0
    max_err = 0.0
    xs = np.linspace(-8, 8, 20001)
    erf_v = np.fromiter((math.erf(v) for v in xs / np.sqrt(2)), float, count=xs.size)
    gelu_exact = 0.5 * xs * (1 + erf_v)
    gelu_tanh = 0.5 * xs * (1 + np.tanh(np.sqrt(2 / np.pi) * (xs + 0.044715 * xs ** 3)))
    max_err = float(np.abs(gelu_exact - gelu_tanh).max())
    print(f"tanh-GELU vs erf-GELU max abs diff over [-8,8]: {max_err:.2e}")

    for n in nodes:
        if n.op_type != "Erf" or n.name in skip:
            continue
        div = prod[n.input[0]]
        assert div.op_type == "Div", (n.name, div.op_type)
        # x is the non-constant side of the Div
        x = div.input[0] if div.input[1] in inits else div.input[1]
        assert x != div.input[1] or div.input[0] not in inits
        add = cons[n.output[0]][0]
        assert add.op_type == "Add", add.op_type
        m1 = cons[add.output[0]][0]
        assert m1.op_type == "Mul", m1.op_type
        fin = cons[m1.output[0]][0]
        assert fin.op_type == "Mul", fin.op_type
        assert x in fin.input, (fin.input, x)
        # each intermediate must have exactly one consumer (no fan-out)
        for t in (div.output[0], n.output[0], add.output[0], m1.output[0]):
            assert len(cons[t]) == 1, (t, len(cons[t]))
        p = f"gelu_tanh_{count}"
        rep = [
            helper.make_node("Mul", [x, x], [p + "_x2"], name=p + "_x2"),
            helper.make_node("Mul", [p + "_x2", "gelu_c2"], [p + "_t1"], name=p + "_t1"),
            helper.make_node("Add", [p + "_t1", "gelu_one"], [p + "_t2"], name=p + "_t2"),
            helper.make_node("Mul", [x, p + "_t2"], [p + "_t3"], name=p + "_t3"),
            helper.make_node("Mul", [p + "_t3", "gelu_k"], [p + "_t4"], name=p + "_t4"),
            helper.make_node("Tanh", [p + "_t4"], [p + "_th"], name=p + "_th"),
            helper.make_node("Add", [p + "_th", "gelu_one"], [p + "_t5"], name=p + "_t5"),
            helper.make_node("Mul", [p + "_t5", "gelu_half"], [p + "_t6"], name=p + "_t6"),
            helper.make_node("Mul", [x, p + "_t6"], [fin.output[0]], name=p + "_out"),
        ]
        start_at[div.name] = rep
        skip.update([div.name, n.name, add.name, m1.name, fin.name])
        count += 1
    if count == 0:
        print("no Erf pattern matched")
        return 0

    out_nodes = []
    for n in nodes:
        if n.name in start_at:
            out_nodes.extend(start_at[n.name])
        elif n.name in skip:
            continue
        else:
            out_nodes.append(n)
    del g.node[:]
    g.node.extend(out_nodes)

    # prune initializers that are no longer referenced
    used = set()
    for n in g.node:
        used.update(n.input)
    used.update(o.name for o in g.output)
    kept = [i for i in g.initializer if i.name in used]
    n_drop = len(g.initializer) - len(kept)
    del g.initializer[:]
    g.initializer.extend(kept)
    print(f"rewrote {count} erf-GELU -> tanh-GELU (+{count * 4} nodes); pruned {n_drop} unused initializers")
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--gemm", action="store_true")
    ap.add_argument("--pe-input", action="store_true")
    ap.add_argument("--promote-inputs", default="", help="comma separated initializer names to turn into graph inputs")
    ap.add_argument("--erf", default="none", choices=["none", "tanh"])
    args = ap.parse_args()

    m = onnx.load(args.src, load_external_data=False)
    global BASE_DIR
    BASE_DIR = os.path.dirname(os.path.abspath(args.src))
    g = m.graph
    print("loaded", args.src, "nodes", len(g.node))
    if args.gemm:
        rewrite_gemm(g)
    if args.pe_input:
        promote_const_input(g, ["pe"])
    if args.promote_inputs:
        promote_const_input(g, [x for x in args.promote_inputs.split(",") if x])
    if args.erf == "tanh":
        rewrite_erf(g)
    onnx.save(m, args.dst)
    print("saved", args.dst)


if __name__ == "__main__":
    main()
