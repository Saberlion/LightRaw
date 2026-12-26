#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Static memory / compute profile of an ONNX graph (written for the OSOR-SDXL q8 UNet).

Loads the model WITHOUT the external weight data (only small external tensors are
inlined so ONNX shape inference can read Reshape/Constant shapes), runs shape
inference and reports the numbers needed to plan NPU segmentation:

  * op histogram
  * weights: bytes as stored, elements, and the size after folding the
    DequantizeLinear nodes offline (fp16 / fp32), split by consumer op type
  * largest intermediate tensors (fp16, as the NPU would hold them)
  * MACs per node type, per attention kind and per structural unit
  * liveness lower bound on simultaneously-live activation bytes per unit and
    for the whole graph (where the peak occurs)
  * attention logits (Softmax inputs) and their size per query chunk
  * a greedy segmentation of the graph along topological order under a
    folded-fp16 weight budget per segment

The exported graph has anonymised node names (node_<Op>_<n>), so "units" are
recovered from the topology: a transformer unit starts at every
LayerNormalization whose input is a residual stream (>= 2 consumers, width in
--res-widths); everything between two transformer units is one "other" unit.

Usage:
  python osor_unet_memory.py <model.onnx> [--json out.json] [--budget-mb 600]
                             [--res-widths 640,1280] [--fix-dim name=value ...]
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto

DT_BYTES = {
    TensorProto.FLOAT: 4, TensorProto.FLOAT16: 2, TensorProto.DOUBLE: 8,
    TensorProto.INT8: 1, TensorProto.UINT8: 1, TensorProto.INT16: 2,
    TensorProto.UINT16: 2, TensorProto.INT32: 4, TensorProto.UINT32: 4,
    TensorProto.INT64: 8, TensorProto.UINT64: 8, TensorProto.BOOL: 1,
}
DT_NAME = {v: k for k, v in vars(TensorProto).items() if k.isupper() and isinstance(v, int)}
INT_TYPES = {TensorProto.INT8, TensorProto.UINT8, TensorProto.INT16, TensorProto.UINT16,
             TensorProto.INT32, TensorProto.UINT32, TensorProto.INT64, TensorProto.UINT64,
             TensorProto.BOOL}


def mb(n):
    return n / (1024.0 * 1024.0)


def gm(n):
    return n / 1e9


def inline_small_external(model, base_dir, limit=1 << 16):
    """Copy small external initializers into raw_data (shape inference needs them)."""
    files = {}
    inlined = 0
    for init in model.graph.initializer:
        if init.data_location != TensorProto.EXTERNAL:
            continue
        info = {e.key: e.value for e in init.external_data}
        offset = int(info.get("offset", "0"))
        length = info.get("length")
        if length is None:
            length = int(np.prod(init.dims)) * DT_BYTES.get(init.data_type, 1) if init.dims else 0
        length = int(length)
        if length > limit:
            continue
        path = os.path.join(base_dir, info.get("location", ""))
        fh = files.get(path)
        if fh is None:
            fh = files[path] = open(path, "rb")
        fh.seek(offset)
        data = fh.read(length)
        del init.external_data[:]
        init.data_location = TensorProto.DEFAULT
        init.raw_data = data
        inlined += 1
    for fh in files.values():
        fh.close()
    return inlined


def dims_of(value_info):
    tt = value_info.type.tensor_type
    return [d.dim_value if d.HasField("dim_value") else None for d in tt.shape.dim]


def numel(dims):
    if dims is None or any(d is None for d in dims):
        return None
    return int(np.prod(dims)) if dims else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--json", default=None)
    ap.add_argument("--budget-mb", type=float, default=600.0)
    ap.add_argument("--res-widths", default="640,1280")
    ap.add_argument("--fix-dim", action="append", default=[],
                    help="symbolic input dim=value (e.g. height=96)")
    args = ap.parse_args()
    res_widths = {int(x) for x in args.res_widths.split(",") if x}

    base_dir = os.path.dirname(os.path.abspath(args.model))
    model = onnx.load(args.model, load_external_data=False)
    graph = model.graph
    fix = dict(kv.split("=", 1) for kv in args.fix_dim)
    for inp in graph.input:
        for d in inp.type.tensor_type.shape.dim:
            if d.HasField("dim_param") and d.dim_param in fix:
                d.dim_value = int(fix[d.dim_param])
                d.ClearField("dim_param")
    inlined = inline_small_external(model, base_dir)
    inferred = onnx.shape_inference.infer_shapes(model, check_type=False)

    shape, etype = {}, {}
    for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        etype[vi.name] = vi.type.tensor_type.elem_type if vi.type.tensor_type.HasField("elem_type") else None
        shape[vi.name] = dims_of(vi)
    inits = {i.name: i for i in graph.initializer}
    for name, init in inits.items():
        shape[name] = list(init.dims)
        etype[name] = init.data_type
    nodes = list(graph.node)

    consumers = collections.defaultdict(list)
    for idx, n in enumerate(nodes):
        for i in n.input:
            if i:
                consumers[i].append(idx)
    graph_outputs = {o.name for o in graph.output}

    # ---- weights ---------------------------------------------------------
    dq_data, dq_scales, dq_aux = {}, {}, set()
    for idx, n in enumerate(nodes):
        if n.op_type == "DequantizeLinear" and n.input[0] in inits:
            dq_data[n.input[0]] = idx
            dq_scales[n.input[0]] = n.input[1]
            dq_aux.update(i for i in n.input[1:] if i)
    dq_outs = {nodes[i].output[0] for i in dq_data.values()}
    dq_out_src = {nodes[i].output[0]: src for src, i in dq_data.items()}

    weight_info = {}
    for name, init in inits.items():
        elements = numel(list(init.dims))
        if elements is not None:
            weight_info[name] = {"elements": elements, "stored": elements * DT_BYTES.get(init.data_type, 1),
                                 "q8": name in dq_data}
    by_cons = collections.defaultdict(lambda: {"tensors": 0, "stored": 0, "elements": 0})
    scale_rank = collections.Counter()
    total = {"stored": 0, "elements": 0, "q8": 0}
    for name, info in weight_info.items():
        if info["q8"]:
            ops = sorted({nodes[i].op_type for i in consumers.get(nodes[dq_data[name]].output[0], [])}) or ["<unused>"]
            scale = inits.get(dq_scales[name])
            scale_rank[len(scale.dims) if scale is not None else -1] += 1
        else:
            ops = sorted({nodes[i].op_type for i in consumers.get(name, [])}) or ["<unused>"]
        key = "+".join(ops)
        c = by_cons[key]
        c["tensors"] += 1
        c["stored"] += info["stored"]
        c["elements"] += info["elements"]
        total["stored"] += info["stored"]
        total["elements"] += info["elements"]
        total["q8"] += info["elements"] if info["q8"] else 0

    # ---- helpers ---------------------------------------------------------
    def elem_bytes(name, fp16=True):
        t, n = etype.get(name), numel(shape.get(name))
        if t is None or n is None:
            return None
        if t in INT_TYPES:
            return n * DT_BYTES[t]
        return n * (2 if fp16 else DT_BYTES[t])

    def macs(n):
        if not n.input:
            return 0
        A = shape.get(n.input[0])
        if n.op_type == "MatMul":
            B = shape.get(n.input[1]) if len(n.input) > 1 else None
            if A is None or B is None or any(d is None for d in A + B) or A[-1] != B[-2]:
                return None
            if len(B) > 2:
                if len(A) < 3 or A[:-2] != B[:-2]:
                    return None
                return numel(A[:-2]) * A[-2] * A[-1] * B[-1]
            return A[-2] * A[-1] * B[-1]
        if n.op_type == "Gemm":
            B = shape.get(n.input[1])
            if A is None or B is None:
                return None
            trans_b = next((a.i for a in n.attribute if a.name == "transB"), 0)
            return numel(A) * (B[0] if trans_b else B[1])
        if n.op_type == "Conv":
            W, O = shape.get(n.input[1]), shape.get(n.output[0])
            if W is None or O is None or numel(O) is None:
                return None
            return numel(O) * (W[1] * W[2] * W[3])
        return 0

    # ---- units -----------------------------------------------------------
    unit_of = {}
    units = []
    seen_starts = set()

    def new_unit(kind, label, width=""):
        uid = len(units)
        units.append({"id": uid, "kind": kind, "label": label, "width": width, "first": None})
        return uid

    cur = new_unit("other", "pre")
    ln_count = collections.Counter()
    for idx, n in enumerate(nodes):
        start = None
        if n.op_type == "LayerNormalization":
            s = shape.get(n.input[0])
            if s and len(s) in (2, 3) and s[-1] in res_widths and len(consumers.get(n.input[0], [])) >= 2 \
                    and n.input[0] not in seen_starts:
                seen_starts.add(n.input[0])
                # a basic transformer block is (self-attn, cross-attn, FF): three
                # residual-stream LayerNormalizations in a row
                ln_count[(s[-1], s[-2])] += 1
                if ln_count[(s[-1], s[-2])] % 3 == 1:
                    start = f"tf_c{s[-1]}_t{s[-2]}_b{ln_count[(s[-1], s[-2])] // 3}"
                    cur = new_unit("tf", start, f"c{s[-1]}_t{s[-2]}")
        unit_of[idx] = cur
    # merge trailing/leading "other" units are kept separate on purpose
    for u in units:
        u.update({"nodes": 0, "first": None, "last": None, "weight_elements": 0, "macs": 0,
                  "max_tensor": 0, "peak_live": 0})

    # ---- sweep -----------------------------------------------------------
    remaining = {name: len(v) for name, v in consumers.items()}
    live, live_bytes = set(), 0
    seen_weight = set()
    # weight-derived tensor -> the source initializers it was produced from
    weight_src = {o: {src} for o, src in dq_out_src.items()}
    peak = (0, "")
    largest = []
    macs_by_op = collections.Counter()
    mm_shapes = collections.defaultdict(lambda: {"count": 0, "macs": 0})
    attention = collections.OrderedDict()
    unknown = 0

    def add_live(name):
        nonlocal live_bytes
        b = elem_bytes(name)
        if b is None:
            return
        if name not in live:
            live.add(name)
            live_bytes += b

    for inp in graph.input:
        if inp.name not in inits:
            add_live(inp.name)
    for o in graph.output:
        remaining[o.name] = max(remaining.get(o.name, 0), 1)

    for idx, n in enumerate(nodes):
        u = units[unit_of[idx]]
        u["nodes"] += 1
        u["first"] = idx if u["first"] is None else u["first"]
        u["last"] = idx
        # Weights are attributed to the first node that has an ACTIVATION input.
        # The exported graph keeps every DequantizeLinear (and some weight
        # Transposes) at the top, so weight-only nodes just propagate
        # "weight-derived" tensors instead of being charged themselves.
        w_inputs = [i for i in n.input if i and (i in weight_info and i not in dq_aux or i in weight_src)]
        act_inputs = [i for i in n.input if i and i not in inits and i not in weight_src]
        sources = set()
        for i in w_inputs:
            sources |= weight_src[i] if i in weight_src else {i}
        if w_inputs and not act_inputs:
            for o in n.output:
                if o:
                    weight_src[o] = set(sources)
        else:
            for src in sources - seen_weight:
                seen_weight.add(src)
                u["weight_elements"] += weight_info[src]["elements"]
        m = macs(n)
        if m is None:
            unknown += 1
            m = 0
        u["macs"] += m
        macs_by_op[n.op_type] += m
        if n.op_type == "MatMul" and m:
            s = mm_shapes[(tuple(shape.get(n.input[0], ())), tuple(shape.get(n.input[1], ())))]
            s["count"] += 1
            s["macs"] += m
        for o in n.output:
            if o in dq_outs or o in weight_src:
                continue
            add_live(o)
            b = elem_bytes(o)
            if b:
                u["max_tensor"] = max(u["max_tensor"], b)
                largest.append((b, o, n.op_type, shape.get(o)))
            if n.op_type == "Softmax":
                s = shape.get(n.input[0])
                if s and len(s) == 4:
                    key = (s[1], s[2], s[3])
                    a = attention.setdefault(key, {"count": 0, "logits_fp16_mb": mb(s[1] * s[2] * s[3] * 2)})
                    a["count"] += 1
        u["peak_live"] = max(u["peak_live"], live_bytes)
        if live_bytes > peak[0]:
            peak = (live_bytes, f"{n.op_type} {n.name}")
        for i in n.input:
            if not i or i in inits or i in graph_outputs:
                continue
            remaining[i] -= 1
            if remaining[i] <= 0 and i in live:
                live.discard(i)
                live_bytes -= elem_bytes(i) or 0

    # drop empty units and merge adjacent "other" units
    merged = []
    for u in units:
        if u["nodes"] == 0:
            continue
        if merged and u["kind"] == "other" and merged[-1]["kind"] == "other":
            t = merged[-1]
            t["nodes"] += u["nodes"]
            t["last"] = u["last"]
            t["weight_elements"] += u["weight_elements"]
            t["macs"] += u["macs"]
            t["max_tensor"] = max(t["max_tensor"], u["max_tensor"])
            t["peak_live"] = max(t["peak_live"], u["peak_live"])
        else:
            merged.append(u)
    units = merged

    # ---- greedy segmentation ---------------------------------------------
    budget = args.budget_mb * 1024 * 1024
    segs, cur_seg = [], None
    for u in units:
        w16 = u["weight_elements"] * 2
        if cur_seg is None or cur_seg["w16"] + w16 > budget:
            cur_seg = {"units": [], "w16": 0, "peak": 0, "macs": 0}
            segs.append(cur_seg)
        cur_seg["units"].append(u["label"])
        cur_seg["w16"] += w16
        cur_seg["peak"] = max(cur_seg["peak"], u["peak_live"])
        cur_seg["macs"] += u["macs"]

    # ---- report ----------------------------------------------------------
    total_macs = sum(macs_by_op.values())
    tf_units = [u for u in units if u["kind"] == "tf"]
    tf_by_label = collections.OrderedDict()
    for u in tf_units:
        t = tf_by_label.setdefault(u["width"], {"n": 0, "params": 0, "macs": 0, "max_tensor": 0, "peak": 0})
        t["n"] += 1
        t["params"] += u["weight_elements"]
        t["macs"] += u["macs"]
        t["max_tensor"] = max(t["max_tensor"], u["max_tensor"])
        t["peak"] = max(t["peak"], u["peak_live"])

    out = {
        "model": os.path.basename(args.model), "nodes": len(nodes), "initializers": len(inits),
        "inputs": [(i.name, shape.get(i.name), DT_NAME.get(etype.get(i.name))) for i in graph.input if i.name not in inits],
        "outputs": [(o.name, shape.get(o.name)) for o in graph.output],
        "op_histogram": dict(collections.Counter(n.op_type for n in nodes).most_common()),
        "weights": {
            "tensors": len(weight_info), "stored_mb": mb(total["stored"]), "params": total["elements"],
            "q8_params": total["q8"], "folded_fp16_mb": mb(total["elements"] * 2),
            "folded_fp32_mb": mb(total["elements"] * 4),
            "q8_scale_rank": {str(k): v for k, v in scale_rank.items()},
            "by_consumer": {k: {"tensors": v["tensors"], "stored_mb": mb(v["stored"]), "params": v["elements"],
                                "folded_fp16_mb": mb(v["elements"] * 2)}
                            for k, v in sorted(by_cons.items(), key=lambda kv: -kv[1]["elements"])},
        },
        "macs": {"total_g": gm(total_macs), "by_op_g": {k: gm(v) for k, v in macs_by_op.most_common()},
                 "unresolvable_nodes": unknown,
                 "matmul_shapes": [{"a": list(k[0]), "b": list(k[1]), "count": v["count"], "macs_g": gm(v["macs"]),
                                   "macs_g_per_call": gm(v["macs"] / v["count"])}
                                  for k, v in sorted(mm_shapes.items(), key=lambda kv: -kv[1]["macs"])]},
        "peak_live_activation": {"fp16_mb": mb(peak[0]), "at": peak[1]},
        "largest_tensors": [{"fp16_mb": mb(b), "shape": s, "op": op} for b, _, op, s in sorted(largest, reverse=True)[:8]],
        "attention": [{"heads": k[0], "q": k[1], "kv": k[2], "count": v["count"], "logits_fp16_mb": v["logits_fp16_mb"],
                       "kind": "self" if k[1] == k[2] else "cross"}
                      for k, v in attention.items()],
        "transformer_units": [{"label": k, "count": v["n"], "params_m": v["params"] / 1e6,
                               "fp16_mb_per_unit": mb(v["params"] / v["n"] * 2), "macs_g_per_unit": gm(v["macs"] / v["n"]),
                               "max_tensor_fp16_mb": mb(v["max_tensor"]), "peak_live_fp16_mb": mb(v["peak"])}
                              for k, v in tf_by_label.items()],
        "units": [{"label": u["label"], "kind": u["kind"], "width": u["width"], "nodes": u["nodes"],
                   "first": u["first"], "last": u["last"],
                   "params_m": u["weight_elements"] / 1e6, "fp16_mb": mb(u["weight_elements"] * 2),
                   "macs_g": gm(u["macs"]), "max_tensor_fp16_mb": mb(u["max_tensor"]),
                   "peak_live_fp16_mb": mb(u["peak_live"])} for u in units],
        "segment_budget_mb": args.budget_mb,
        "segments": [{"units": len(s["units"]), "weight_fp16_mb": mb(s["w16"]), "unit_peak_live_fp16_mb": mb(s["peak"]),
                      "macs_g": gm(s["macs"]), "first_unit": s["units"][0], "last_unit": s["units"][-1]}
                     for s in segs],
    }

    w = out["weights"]
    print(f"model {out['model']}: {out['nodes']} nodes, {out['initializers']} initializers "
          f"({inlined} small external inlined); unresolvable MAC nodes: {unknown}")
    print("inputs :", out["inputs"])
    print("outputs:", out["outputs"])
    print("op histogram:", out["op_histogram"])
    print(f"\nWEIGHTS: {w['tensors']} tensors; stored {w['stored_mb']:.0f} MB; params {w['params']/1e9:.3f} G "
          f"(q8 {w['q8_params']/1e9:.3f} G, scale rank {w['q8_scale_rank']})")
    print(f"  after folding DequantizeLinear offline: fp16 {w['folded_fp16_mb']:.0f} MB, fp32 {w['folded_fp32_mb']:.0f} MB")
    print("  by consumer op:")
    for k, v in w["by_consumer"].items():
        print(f"    {k:24s} tensors {v['tensors']:5d}  stored {v['stored_mb']:7.0f} MB  params {v['params']/1e6:8.1f} M  "
              f"folded fp16 {v['folded_fp16_mb']:6.0f} MB")
    print(f"\nMACS (one forward): {out['macs']['total_g']:.0f} G  by op: "
          + ", ".join(f"{k} {v:.0f}G" for k, v in out["macs"]["by_op_g"].items() if v >= 0.5))
    print("MatMul shapes by total MACs (top 10):")
    for s in out["macs"]["matmul_shapes"][:10]:
        print(f"    x{s['count']:4d}  {s['a']} x {s['b']}   {s['macs_g_per_call']:.3f} G/call   total {s['macs_g']:.0f} G")
    print(f"PEAK live activations (liveness lower bound, fp16): {out['peak_live_activation']['fp16_mb']:.0f} MB "
          f"at {out['peak_live_activation']['at']}")
    print("largest tensors:")
    for t in out["largest_tensors"]:
        print(f"    fp16 {t['fp16_mb']:6.1f} MB  {t['shape']}  {t['op']}")
    print("attention (Softmax inputs):")
    for a in out["attention"]:
        per = {c: mb(a["heads"] * min(c, a["q"]) * a["kv"] * 2) for c in (1024, 2304)}
        print(f"    {a['kind']:5s} x{a['count']:3d}  [{a['heads']},{a['q']},{a['kv']}]  logits fp16 {a['logits_fp16_mb']:6.1f} MB")
    print("transformer units (residual-stream LayerNormalization starts):")
    for t in out["transformer_units"]:
        print(f"    {t['label']:14s} x{t['count']:3d}  params/unit {t['params_m']/t['count']:6.1f} M  "
              f"fp16/unit {t['fp16_mb_per_unit']:5.0f} MB  MACs/unit {t['macs_g_per_unit']:5.1f} G  "
              f"max tensor {t['max_tensor_fp16_mb']:5.1f} MB  peak live {t['peak_live_fp16_mb']:5.0f} MB")
    other_units = [u for u in units if u["kind"] == "other"]
    print(f"units: {len(units)} ({len(tf_units)} transformer blocks, {len(other_units)} other)")
    attributed = sum(u["weight_elements"] for u in units)
    print(f"    weights attributed to units: {attributed / 1e6:.1f} M params of {total['elements'] / 1e6:.1f} M "
          f"({len(seen_weight)} source tensors)")
    for u in other_units:
        print(f"    other unit '{u['label']}': nodes {u['nodes']}  params {u['weight_elements'] / 1e6:.1f} M  "
              f"fp16 {mb(u['weight_elements'] * 2):.0f} MB  MACs {gm(u['macs']):.0f} G  "
              f"max tensor {mb(u['max_tensor']):.0f} MB  peak live {mb(u['peak_live']):.0f} MB")
    print(f"GREEDY SEGMENTS under a folded-fp16 weight budget of {args.budget_mb:.0f} MB: {len(segs)} segments")
    for i, s in enumerate(out["segments"]):
        print(f"    seg{i:02d}: units {s['units']:3d}  weights fp16 {s['weight_fp16_mb']:6.0f} MB  "
              f"unit peak-live fp16 {s['unit_peak_live_fp16_mb']:5.0f} MB  MACs {s['macs_g']:6.0f} G  "
              f"[{s['first_unit']} .. {s['last_unit']}]")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print(f"\njson written: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
