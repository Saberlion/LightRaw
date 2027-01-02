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
    for n in g.node:
        if n.op_type == "Mul" and n.name.endswith("/ffn/Mul_1_gain") and len(n.input) == 2:
            x, gain = n.input
            sx, sg = shapes.get(x), shapes.get(gain)
            if sx and sg and len(sx) == 3 and len(sg) == 3 and sg[1] == 1 and sx[1] != 1 and sx[0] == sg[0] and sx[2] == sg[2]:
                reps_name = f"/npu_rw/gain_reps_{count}"
                tile_out = f"/npu_rw/gain_tile_{count}"
                g.initializer.append(numpy_helper.from_array(np.array([1, sx[1], 1], np.int64), reps_name))
                new_nodes.append(helper.make_node("Tile", [gain, reps_name], [tile_out], name=f"/npu_rw/gain_tile_{count}"))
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
