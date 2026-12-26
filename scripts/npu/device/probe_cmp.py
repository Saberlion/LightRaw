"""Compare device probe outputs with ORT references.
usage: probe_cmp.py <dir with probe.<i>.bin, ref.<i>.bin and probe.nodes>"""
import os
import sys

import numpy as np

d = sys.argv[1]
nodes = [line.strip() for line in open(os.path.join(d, "probe.nodes")) if line.strip()]
for i, node in enumerate(nodes):
    fp, fr = os.path.join(d, "probe.%d.bin" % i), os.path.join(d, "ref.%d.bin" % i)
    if not (os.path.exists(fp) and os.path.exists(fr)):
        print("probe[%d] %s: missing file (device %s, ref %s)" % (i, node, os.path.exists(fp), os.path.exists(fr)))
        continue
    a, b = np.fromfile(fr, np.float32), np.fromfile(fp, np.float32)
    if a.size != b.size:
        print("probe[%d] %s: size ref %d device %d" % (i, node, a.size, b.size))
        continue
    ok = np.isfinite(a) & np.isfinite(b)
    a64, b64 = a[ok].astype(np.float64), b[ok].astype(np.float64)
    cos = float(a64 @ b64 / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))
    print("probe[%d] %-54s cos %.6f maxdiff %.4f ref[%.3f..%.3f] dev[%.3f..%.3f]" % (
        i, node[-54:], cos, float(np.abs(a64 - b64).max()), a.min(), a.max(), b.min(), b.max()))
