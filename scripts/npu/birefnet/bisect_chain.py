"""Bisect a device chain run: compare every boundary tensor pulled from the
device with the host stub model's value for the same tensor (same input).
usage: bisect_chain.py <chain_dir> <stub.onnx> <input.f32> <device_dir> [first N]
Prints tensors in chain order and flags the first mismatches."""
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

chain_dir, stub, xfile, devdir = sys.argv[1:5]
limit = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
chain = json.load(open(os.path.join(chain_dir, "chain.json")))
ids = {}
ids[chain["graph_input"][0]] = "in"
order = []  # (id, tensor name, producing step)
for step in chain["steps"]:
    outs = step["outputs"] if step["kind"] == "phase" else [step["outputs"]["out"]]
    for t in outs:
        if t in chain["graph_output"]:
            ids[t] = "final"
        else:
            ids[t] = str(len(ids))
        order.append((ids[t], t, step["step"]))
    for k in (("feat", "loc", "mod") if step["kind"] == "kernel" else ()):
        pass
m = onnx.load(stub, load_external_data=False)
dtype_of = {o.name: o.type.tensor_type.elem_type for o in m.graph.output}
# tensor dtypes: f16 for ds_* interfaces, f32 otherwise (see the phase ONNX files)
names = [t for _, t, _ in order]
known = {o.name for o in m.graph.output}
for n in names:
    if n not in known:
        m.graph.output.append(onnx.helper.make_empty_tensor_value_info(n))
opt = ort.SessionOptions()
opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(m.SerializeToString(), opt, providers=["CPUExecutionProvider"])
x = np.fromfile(xfile, dtype=np.float32).reshape(1, 3, 1024, 1024)
vals = sess.run(names, {m.graph.input[0].name: x})
val_of = dict(zip(names, vals))
bad = 0
shown = 0
cos_all = []
for tid, t, producer in order:
    if tid == "final":
        f = os.path.join(devdir, "out_final.bin")
        dt = np.float32
    else:
        f = os.path.join(devdir, f"t{tid}.bin")
        dt = np.float16 if ("/ds_" in t) else np.float32
    if not os.path.exists(f):
        print(f"MISSING {tid} {t[-70:]}")
        bad += 1
        continue
    got = np.fromfile(f, dtype=dt)
    ref = np.asarray(val_of[t]).ravel()
    if got.size != ref.size:
        print(f"SIZE {tid} {t[-70:]} dev {got.size} host {ref.size} ({dt.__name__})")
        bad += 1
        continue
    g = got.astype(np.float64)
    r = ref.astype(np.float64)
    finite = np.isfinite(g)
    cos = float(g[finite] @ r[finite] / (np.linalg.norm(g[finite]) * np.linalg.norm(r[finite]) + 1e-30)) if finite.any() else 0.0
    rel = float(np.abs(g - r).max() / (np.abs(r).max() + 1e-30))
    ok = cos > 0.995 and finite.all()
    cos_all.append((cos, rel, producer, t))
    if not ok:
        bad += 1
        if shown < limit:
            shown += 1
            print(f"MISMATCH {tid:5s} cos {cos:.5f} relmax {rel:.4f} nonfinite {int((~finite).sum())} dev[{g.min():.3g},{g.max():.3g}] host[{r.min():.3g},{r.max():.3g}] {producer:14s} {t[-64:]}")
print(f"checked {len(order)} boundary tensors, mismatches {bad}")
print("lowest cos:")
for cos, rel, producer, t in sorted(cos_all)[:6]:
    print(f"   cos {cos:.6f} relmax {rel:.4f} {producer:14s} {t[-64:]}")
by_step = {}
for cos, rel, producer, t in cos_all:
    by_step.setdefault(producer, []).append(cos)
print("min cos per step:", {k: round(min(v), 6) for k, v in by_step.items()})
