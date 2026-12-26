import numpy as np

d = "/home/w/cann92/work/osor/rwcheck/"
dev = np.fromfile(d + "device_output.bin", np.float32).astype(np.float64)
rw = np.fromfile(d + "check_rw.f32", np.float32).astype(np.float64)
orig = np.fromfile(d + "check_orig.f32", np.float32).astype(np.float64)
for nm, ref in (("rw3 (tanh-GELU, folded)", rw), ("orig q8", orig)):
    cos = float(ref @ dev / (np.linalg.norm(ref) * np.linalg.norm(dev) + 1e-30))
    df = np.abs(ref - dev)
    print(f"device vs {nm:24s} cos {cos:.6f}  maxdiff {df.max():.4g}  mean|d| {df.mean():.4g}  "
          f">0.05: {int((df > 0.05).sum())} >0.1: {int((df > 0.1).sum())}  nonfinite {int((~np.isfinite(dev)).sum())}")
print("dev range", dev.min(), dev.max(), "mean", dev.mean())
print("ref range", rw.min(), rw.max(), "mean", rw.mean())
