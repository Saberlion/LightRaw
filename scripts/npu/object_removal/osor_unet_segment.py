"""Split the rewritten OSOR-SDXL UNet (unet_rw3.onnx) into sequential segments
small enough for OMG to compile (the whole graph fails only because OMG's
compiled-model buffer is a uint32: 5.14 GB > 4 GiB; the device also caps one
DMA buffer at 1.5 GiB).

Segmentation is along topological order, greedy by the fp16 weight bytes a node
first consumes.  For each cut the crossing tensors are all tensors produced
before the cut and consumed after it (this includes the UNet skip connections).

The script prints a budget report and writes (optionally) one self-contained
ONNX per segment (weights copied from the external data file into raw_data;
each segment stays below the 2 GB protobuf limit).

usage: osor_unet_segment.py <rw.onnx> <outdir> [--budget-mb 800] [--write]
"""
import argparse
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# onnx.TensorProto element sizes: 1 FLOAT, 2 UINT8, 3 INT8, 4 UINT16, 5 INT16,
# 6 INT32, 7 INT64, 9 BOOL, 10 FLOAT16, 11 DOUBLE, 12 UINT32, 13 UINT64, 16 BFLOAT16
DT_BYTES = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2, 11: 8, 12: 4, 13: 8, 16: 2}
DT_NAME = {v: k for k, v in vars(TensorProto).items() if k.isupper() and isinstance(v, int)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("outdir")
    ap.add_argument("--budget-mb", type=float, default=800.0)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--cuts", default="", help="comma-separated node indices overriding the weight budget")
    args = ap.parse_args()

    src_dir = os.path.dirname(os.path.abspath(args.src))
    m = onnx.load(args.src, load_external_data=False)
    g = m.graph
    nodes = list(g.node)
    inits = {i.name: i for i in g.initializer}
    n0 = len(nodes)

    # shape inference (weights not loaded): gives every tensor's shape/dtype
    inf = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
    vi = {}
    for v in list(inf.graph.input) + list(inf.graph.value_info) + list(inf.graph.output):
        tt = v.type.tensor_type
        if tt.HasField("shape"):
            vi[v.name] = (tt.elem_type, [d.dim_value if d.HasField("dim_value") else (d.dim_param or None)
                                         for d in tt.shape.dim])
    for i in g.initializer:
        vi.setdefault(i.name, (i.data_type, list(i.dims)))
    missing = set()
    for n in nodes:
        for t in list(n.input) + list(n.output):
            if t and t not in vi:
                missing.add(t)
    print(f"nodes {n0}; tensors without inferred shape: {len(missing)} {list(missing)[:5]}")

    def tensor_bytes(t):
        dt, shape = vi.get(t, (None, None))
        if dt is None or shape is None or any(d is None for d in shape):
            return None
        n = 1
        for d in shape:
            n *= d
        return n * DT_BYTES.get(dt, 2)

    # weight attribution: an initializer belongs to its first consumer node
    first_use = {}
    for idx, n in enumerate(nodes):
        for inp in n.input:
            if inp in inits and inp not in first_use:
                first_use[inp] = idx
    wbytes = [0] * n0
    wcount = [0] * n0
    for name, idx in first_use.items():
        b = tensor_bytes(name)
        wbytes[idx] += b or 0
        wcount[idx] += 1
    total_w = sum(wbytes)
    print(f"total weight bytes {total_w / 2**20:.0f} MiB in {len(first_use)} initializers")

    budget = args.budget_mb * 2**20
    if args.cuts:
        cuts = [0] + sorted(set(int(x) for x in args.cuts.split(",") if x.strip())) + [n0]
        if any(c <= 0 or c >= n0 for c in cuts[1:-1]):
            raise ValueError(f"cuts must be within 1..{n0-1}: {cuts}")
    else:
        cuts = [0]
        acc = 0
        for idx in range(n0):
            if acc + wbytes[idx] > budget and idx > cuts[-1] and acc > 0:
                cuts.append(idx)
                acc = 0
            acc += wbytes[idx]
        cuts.append(n0)

    # crossing tensors at each cut
    def crossing(cut):
        if cut <= 0 or cut >= n0:
            return set()
        pb = {i.name for i in g.input}
        for n in nodes[:cut]:
            pb.update(x for x in n.output if x)
        ca = set()
        for n in nodes[cut:]:
            ca.update(x for x in n.input if x)
        return pb & ca

    g_out = {o.name for o in g.output}
    g_in = {i.name for i in g.input}
    print(f"\nbudget {args.budget_mb:.0f} MiB -> {len(cuts) - 1} segments")
    cross = [crossing(c) for c in cuts]
    # sanity: a tensor must not cross more than... report sizes
    for k in range(len(cuts) - 1):
        a, b = cuts[k], cuts[k + 1]
        w = sum(wbytes[a:b])
        ins = (cross[k] | g_in) & set(x for n in nodes[a:b] for x in n.input)
        outs = (cross[k + 1] | g_out) & set(x for n in nodes[a:b] for x in n.output)
        inb = sum(tensor_bytes(t) or 0 for t in ins) / 2**20
        outb = sum(tensor_bytes(t) or 0 for t in outs) / 2**20
        print(f"  seg{k}: nodes [{a},{b}) {b - a:5d}  weights {w / 2**20:7.0f} MiB  "
              f"inputs {len(ins):3d} ({inb:6.1f} MiB)  outputs {len(outs):3d} ({outb:6.1f} MiB)")
        print(f"        in:  {sorted(ins)[:6]}{' ...' if len(ins) > 6 else ''}")
        print(f"        out: {sorted(outs)[:6]}{' ...' if len(outs) > 6 else ''}")

    if not args.write:
        return

    os.makedirs(args.outdir, exist_ok=True)
    # external data location base dir: rw3 references unet_dq_fold.onnx.data in src_dir
    cache = {}

    def load_tensor(ti):
        info = {e.key: e.value for e in ti.external_data}
        loc = info.get("location", "")
        offset = int(info.get("offset", "0"))
        length = int(info.get("length", "0") or 0)
        path = os.path.join(src_dir, loc) if not os.path.isabs(loc) else loc
        # derive length from dims if absent
        if length == 0:
            n = 1
            for d in ti.dims:
                n *= d
            length = n * DT_BYTES.get(ti.data_type, 2)
        fh = cache.get(path)
        if fh is None:
            fh = cache[path] = open(path, "rb")
        fh.seek(offset)
        raw = fh.read(length)
        return raw

    for k in range(len(cuts) - 1):
        a, b = cuts[k], cuts[k + 1]
        seg_nodes = nodes[a:b]
        ins = (cross[k] | g_in) & set(x for n in seg_nodes for x in n.input)
        outs = (cross[k + 1] | g_out) & set(x for n in seg_nodes for x in n.output)
        used = set(x for n in seg_nodes for x in n.input) & set(inits)

        new_inits = []
        for name in used:
            ti = inits[name]
            if ti.data_location == TensorProto.EXTERNAL:
                raw = load_tensor(ti)
                new_inits.append(numpy_helper.from_array(
                    np.frombuffer(raw, dtype=np.dtype(np.uint8)).copy().view(
                        np.dtype(onnx.helper.tensor_dtype_to_np_dtype(ti.data_type))).reshape(list(ti.dims)),
                    name))
            else:
                new_inits.append(ti)

        in_vis = [helper.make_tensor_value_info(t, vi[t][0] if t in vi else TensorProto.FLOAT,
                                                vi[t][1] if t in vi else None) for t in sorted(ins)]
        out_vis = [helper.make_tensor_value_info(t, vi[t][0] if t in vi else TensorProto.FLOAT,
                                                 vi[t][1] if t in vi else None) for t in sorted(outs)]
        missing_in = [t for t in ins if t not in vi]
        missing_out = [t for t in outs if t not in vi]
        if missing_in or missing_out:
            print("  !! shape missing for", missing_in[:3], missing_out[:3])
        sg = helper.make_graph(seg_nodes, f"unet_seg{k}", in_vis, out_vis, initializer=new_inits)
        sm = helper.make_model(sg, opset_imports=[helper.make_opsetid("", 18)], producer_name="lightraw-unet-seg")
        path = os.path.join(args.outdir, f"unet_seg{k}.onnx")
        onnx.save(sm, path)
        print(f"  wrote {path} ({os.path.getsize(path) / 2**20:.0f} MiB, {len(seg_nodes)} nodes, "
              f"{len(new_inits)} inits, {len(ins)} in, {len(outs)} out)")
    for fh in cache.values():
        fh.close()


if __name__ == "__main__":
    main()
