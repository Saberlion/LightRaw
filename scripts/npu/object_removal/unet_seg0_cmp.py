import json
import os
import numpy as np

d = "/mnt/c/workspace/LightRaw/tmp-npu/unetstaging/"
meta = json.load(open(d + "seg0_meta.json"))
names = meta["output_names"]
shapes = meta["out_shapes"]
print(len(names), "outputs")
for i, (nm, sh) in enumerate(zip(names, shapes)):
    ref = np.fromfile(d + f"seg0_ref{i}.f32", np.float32).astype(np.float64)
    devf = d + f"seg0_out.{i}.bin"
    raw = np.fromfile(devf, np.uint8)
    # fp16 expected: 2 bytes/elem
    n = ref.size
    if raw.size == 2 * n:
        dev = raw.view(np.float16).astype(np.float64)
    elif raw.size == 4 * n:
        dev = raw.view(np.float32).astype(np.float64)
    else:
        print(i, nm, "size mismatch", raw.size, n)
        continue
    cos = float(ref @ dev / (np.linalg.norm(ref) * np.linalg.norm(dev) + 1e-30))
    md = float(np.abs(ref - dev).max())
    print(f"  out{i:2d} {nm:10s} {sh}  cos {cos:.6f}  maxdiff {md:.4g}  ref[{ref.min():.3f},{ref.max():.3f}]  dev[{dev.min():.3f},{dev.max():.3f}]")
