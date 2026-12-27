"""Compare two raw f32 tensor dumps: cos, maxdiff, meandiff, NaN/Inf, sign agreement.
usage: python compare_tensor_dump.py <got.f32> <ref.f32>
"""
import sys
import numpy as np

got = np.fromfile(sys.argv[1], dtype=np.float32)
ref = np.fromfile(sys.argv[2], dtype=np.float32)
if got.size != ref.size:
    raise SystemExit(f"size mismatch: got {got.size} ref {ref.size}")
finite = np.isfinite(got) & np.isfinite(ref)
g, r = got[finite].astype(np.float64), ref[finite].astype(np.float64)
cos = float(g @ r / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-30))
d = np.abs(g - r)
print(f"size {got.size} nonfinite {int((~np.isfinite(got)).sum())} cos {cos:.7f} maxdiff {d.max():.5f} "
      f"meandiff {d.mean():.6f} sign_agree {(np.sign(g) == np.sign(r)).mean():.5%} "
      f"got[{got.min():.4f},{got.max():.4f}] ref[{ref.min():.4f},{ref.max():.4f}]")
