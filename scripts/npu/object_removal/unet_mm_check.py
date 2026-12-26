"""cos(device output, numpy gold) for the unet micro models in a directory."""
import glob
import json
import os
import sys

import numpy as np

d = sys.argv[1]
meta = json.load(open(os.path.join(d, "unet_mm_meta.json")))
for name in sorted(meta):
    g = os.path.join(d, name + ".gold0.bin")
    dev = os.path.join(d, name + ".dev0.bin")
    if not (os.path.exists(g) and os.path.exists(dev)):
        print(f"  {name}: missing gold/device file")
        continue
    a = np.fromfile(g, np.float32).astype(np.float64)
    b = np.fromfile(dev, np.float32).astype(np.float64)
    if a.size != b.size or a.size == 0:
        print(f"  {name}: size gold {a.size} device {b.size}")
        continue
    ok = np.isfinite(a) & np.isfinite(b)
    cos = float(a[ok] @ b[ok] / (np.linalg.norm(a[ok]) * np.linalg.norm(b[ok]) + 1e-30))
    print(f"  {name:11s} cos {cos:.6f}  maxdiff {float(np.abs(a[ok] - b[ok]).max()):.4e}  "
          f"nonfinite {int((~np.isfinite(b)).sum())}  n {a.size}")
