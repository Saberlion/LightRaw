"""Split an ONNX graph at explicit node boundaries (for XE90 .om memory limits).

The XE90 `.om` route cannot restore a graph whose memory assignment exceeds
INT_MAX: the OSOR encoder/decoder fp32 graphs need 2,415,919,616 B (2304 MiB)
and fail with "memory size is large than int max" in GetAvailableMemOffset.
Splitting the graph at natural downsample/upsample boundaries brings each
part's memory below that and below the 1.5 GiB single-DMA-buffer cap.

usage: osor_graph_split.py <model.onnx> <outdir> --cuts 41,81,121,178,213
  cut k means: segment ends before node k (segments = [0,c1),[c1,c2),...,[cn,N)).
  With --write the segments are written as <outdir>/<basename>_seg<k>.onnx
  (self-contained: weights inlined, shape/dtype of boundary tensors from
  onnx.shape_inference).
"""
import argparse
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

DT_BYTES = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2, 11: 8, 12: 4, 13: 8, 16: 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("outdir")
    ap.add_argument("--cuts", required=True)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--prefix", default="")
    args = ap.parse_args()

    m = onnx.load(args.model)
    g = m.graph
    nodes = list(g.node)
    n0 = len(nodes)
    cuts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = [0] + cuts + [n0]
    assert all(0 < c < n0 for c in cuts[1:-1]) and cuts == sorted(cuts)

    inf = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
    vi = {}
    for v in list(inf.graph.input) + list(inf.graph.value_info) + list(inf.graph.output):
        tt = v.type.tensor_type
        if tt.HasField("shape"):
            vi[v.name] = (tt.elem_type, [d.dim_value if d.HasField("dim_value") else None for d in tt.shape.dim])
    for i in g.initializer:
        vi.setdefault(i.name, (i.data_type, list(i.dims)))
    inits = {i.name: i for i in g.initializer}
    g_in = {i.name for i in g.input}
    g_out = {o.name for o in g.output}

    def tbytes(t):
        dt, sh = vi[t]
        n = 1
        for d in sh:
            n *= d or 0
        return n * DT_BYTES.get(dt, 4)

    def crossing(cut):
        if cut <= 0 or cut >= n0:
            return set()
        pb = set(g_in)
        for n in nodes[:cut]:
            pb.update(x for x in n.output if x)
        ca = set()
        for n in nodes[cut:]:
            ca.update(x for x in n.input if x)
        return pb & ca

    print(f"{os.path.basename(args.model)}: {n0} nodes; cuts {cuts[1:-1]}")
    if args.write:
        os.makedirs(args.outdir, exist_ok=True)
    for k in range(len(cuts) - 1):
        a, b = cuts[k], cuts[k + 1]
        seg = nodes[a:b]
        ins = crossing(a) | g_in
        ins &= set(x for n in seg for x in n.input)
        outs = crossing(b) | g_out
        outs &= set(x for n in seg for x in n.output)
        w = sum(tbytes(x) for x in {i for n in seg for i in n.input if i in inits})
        inb = sum(tbytes(t) for t in ins) / 2**20
        outb = sum(tbytes(t) for t in outs) / 2**20
        print(f"  seg{k}: nodes [{a},{b}) {b - a:4d}  weights {w / 2**20:7.1f} MiB  "
              f"in {len(ins):2d} ({inb:6.1f} MiB)  out {len(outs):2d} ({outb:6.1f} MiB)")
        print(f"        in:  {sorted(ins)}")
        print(f"        out: {sorted(outs)}")

        if not args.write:
            continue
        seg_inits = [inits[x] for x in {i for n in seg for i in n.input if i in inits}]
        in_vi = [helper.make_tensor_value_info(t, vi[t][0], vi[t][1]) for t in sorted(ins)]
        out_vi = [helper.make_tensor_value_info(t, vi[t][0], vi[t][1]) for t in sorted(outs)]
        sg = helper.make_graph(seg, f"seg{k}", in_vi, out_vi, initializer=seg_inits)
        sm = helper.make_model(sg, opset_imports=list(m.opset_import), producer_name="lightraw-split")
        base = args.prefix or os.path.splitext(os.path.basename(args.model))[0]
        path = os.path.join(args.outdir, f"{base}_seg{k}.onnx")
        onnx.save(sm, path)
        print(f"        wrote {path} ({os.path.getsize(path) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
