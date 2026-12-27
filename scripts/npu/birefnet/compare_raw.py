"""Compare two raw tensor dumps element-wise.
usage: compare_raw.py <got> <ref> <f16|f32>
"""
import sys
import numpy as np

dt = {"f16": np.float16, "f32": np.float32}[sys.argv[3]]
got = np.fromfile(sys.argv[1], dtype=dt).astype(np.float64)
ref = np.fromfile(sys.argv[2], dtype=dt).astype(np.float64)
if got.size != ref.size:
    raise SystemExit(f"size mismatch got {got.size} ref {ref.size}")
finite = np.isfinite(got) & np.isfinite(ref)
g, r = got[finite], ref[finite]
cos = float(g @ r / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-30))
d = np.abs(g - r)
print(f"size {got.size} nonfinite {int((~np.isfinite(got)).sum())} cos {cos:.6f} maxdiff {d.max():.4f} "
      f"meandiff {d.mean():.6f} exact {float((g == r).mean()):.4%} got[{got.min():.4g},{got.max():.4g}] ref[{ref.min():.4g},{ref.max():.4g}]")
