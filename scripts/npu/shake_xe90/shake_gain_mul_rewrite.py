"""Rewrite shake gated-FFN broadcast gain Mul into Tile + same-shape Mul.

The device rejects Mul(x[1152,144,80], gain[1152,1,80]) (broadcast over the middle
dim) in elementary_lib/fe_lib, creating CPU islands that push NPUCL partitions >9
and roll the whole segment back to CPUCL. Expanding gain with Tile to the full
shape makes the Mul same-shape (supported eltwise), removing those CPU islands.

usage: shake_gain_mul_rewrite.py <in.onnx> <out.onnx> [--verify]
"""
import argparse

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dynamic", action="store_true",
                    help="make gain data-dependent (x input-derived scalar 1.0) so OMG cannot "
                         "constant-fold the Tile into a huge weight; keeps the model small")
    ap.add_argument("--input", default="input", help="graph input name for the dynamic scalar")
    ap.add_argument("--transpose", action="store_true",
                    help="rewrite via transpose to last-dim broadcast Mul (no Tile materialization, "
                         "keeps model small) instead of Tile+same-shape Mul")
    a = ap.parse_args()
    m = shape_inference.infer_shapes(onnx.load(a.src), check_type=False, strict_mode=False)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
              for v in list(g.value_info) + list(g.input) + list(g.output)}
    for i in g.initializer:
        shapes.setdefault(i.name, list(i.dims))
    new_nodes = []
    count = 0
    dyn_one = None
    if a.dynamic:
        opset = max((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), default=13)
        mean = "/npu_rw/dyn_mean"
        zero = "/npu_rw/dyn_zero"
        dyn_one = "/npu_rw/dyn_one"
        if opset >= 18:
            g.initializer.append(numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "/npu_rw/dyn_axes"))
            new_nodes.append(helper.make_node("ReduceMean", [a.input, "/npu_rw/dyn_axes"], [mean], keepdims=0))
        else:
            new_nodes.append(helper.make_node("ReduceMean", [a.input], [mean], axes=[0, 1, 2, 3], keepdims=0))
        g.initializer.append(numpy_helper.from_array(np.array(0.0, np.float32), "/npu_rw/dyn_c0"))
        g.initializer.append(numpy_helper.from_array(np.array(1.0, np.float32), "/npu_rw/dyn_c1"))
        new_nodes.append(helper.make_node("Mul", [mean, "/npu_rw/dyn_c0"], [zero]))
        new_nodes.append(helper.make_node("Add", [zero, "/npu_rw/dyn_c1"], [dyn_one]))
    for n in g.node:
        if n.op_type == "Mul" and n.name.endswith("/ffn/Mul_1_gain") and len(n.input) == 2:
            x, gain = n.input
            sx, sg = shapes.get(x), shapes.get(gain)
            if sx and sg and len(sx) == 3 and len(sg) == 3 and sg[1] == 1 and sx[1] != 1 and sx[0] == sg[0] and sx[2] == sg[2]:
                if a.transpose:
                    xt = f"/npu_rw/gain_xt_{count}"
                    gt = f"/npu_rw/gain_gt_{count}"
                    mt = f"/npu_rw/gain_mt_{count}"
                    new_nodes.append(helper.make_node("Transpose", [x], [xt], perm=[0, 2, 1], name=f"/npu_rw/gain_xt_{count}"))
                    new_nodes.append(helper.make_node("Transpose", [gain], [gt], perm=[0, 2, 1], name=f"/npu_rw/gain_gt_{count}"))
                    new_nodes.append(helper.make_node("Mul", [xt, gt], [mt], name=f"/npu_rw/gain_mt_{count}"))
                    new_nodes.append(helper.make_node("Transpose", [mt], [n.output[0]], perm=[0, 2, 1], name=n.name + "_tr"))
                    count += 1
                    continue
                reps_name = f"/npu_rw/gain_reps_{count}"
                tile_out = f"/npu_rw/gain_tile_{count}"
                g.initializer.append(numpy_helper.from_array(np.array([1, sx[1], 1], np.int64), reps_name))
                tile_in = gain
                if dyn_one is not None:
                    gain_dyn = f"/npu_rw/gain_dyn_{count}"
                    new_nodes.append(helper.make_node("Mul", [gain, dyn_one], [gain_dyn], name=f"/npu_rw/gain_dyn_{count}"))
                    tile_in = gain_dyn
                new_nodes.append(helper.make_node("Tile", [tile_in, reps_name], [tile_out], name=f"/npu_rw/gain_tile_{count}"))
                new_nodes.append(helper.make_node("Mul", [x, tile_out], [n.output[0]], name=n.name + "_same"))
                count += 1
                continue
        new_nodes.append(n)
    if not count:
        raise RuntimeError("no eligible gain broadcast Mul found")
    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    onnx.save(m, a.dst)
    print(f"rewrote {count} gain broadcast Mul -> Tile+same-shape Mul; nodes now {len(g.node)}")
    if a.verify:
        import onnxruntime as ort
        sessions = [ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (a.src, a.dst)]
        rng = np.random.default_rng(24)
        feeds = {}
        for inp in sessions[0].get_inputs():
            sh = [d if isinstance(d, int) else 1 for d in inp.shape]
            feeds[inp.name] = (rng.standard_normal(sh) * 0.02).astype(np.float32)
        ya, yb = [s.run(None, feeds) for s in sessions]
        for i, (u, v) in enumerate(zip(ya, yb)):
            if not np.array_equal(u, v):
                print(f"out{i}: maxdiff {np.abs(u - v).max():.6f} meanabs {np.abs(u - v).mean():.6f}")
            else:
                print(f"out{i}: bit-identical")


if __name__ == "__main__":
    main()
