"""Test vectors for the custom DeformableSample kernel (f16 feat/mod, f32 loc).

The kernel loads a 28-row strip centred on the output row (K>=25), so the
sampling y coordinate must stay within +-12 rows of h (K>=25) or +-3 rows
(K<25, 9-row strip); x is unrestricted.

usage: python deform_sample_kernel_vectors.py H K [output_dir]
"""
import sys
import numpy as np

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/home/w/cann92/work/birefnet"
H = int(sys.argv[1]) if len(sys.argv) > 1 else 32
K = int(sys.argv[2]) if len(sys.argv) > 2 else 49
OUT_DIR = sys.argv[3] if len(sys.argv) > 3 else "/home/w/cann92/work/birefnet"
C, W = 64, H
REACH = 12 if K >= 25 else 3
rng = np.random.default_rng(20261227)

feat = rng.standard_normal((1, C, H, W)).astype(np.float16)
mod = rng.uniform(0.0, 1.0, (1, 1, 1, K, H, W)).astype(np.float16)
hh = np.arange(H)[:, None]
y = np.clip(hh + rng.uniform(-float(REACH), float(REACH), (K, H, W)), 0.0, W - 1.0)
x = rng.uniform(0.0, W - 1.0, (K, H, W))
loc = np.zeros((1, 1, K, 2, H, W), dtype=np.float32)
loc[0, 0, :, 0] = y
loc[0, 0, :, 1] = x

feat32 = feat.astype(np.float32).reshape(C, H * W)
mod32 = mod.astype(np.float32)
ref = np.zeros((1, 1, C, K, H, W), dtype=np.float32)
for k in range(K):
    yy = np.clip(loc[0, 0, k, 0], 0.0, W - 1.0)
    xx = np.clip(loc[0, 0, k, 1], 0.0, W - 1.0)
    y0i, x0i = np.floor(yy).astype(np.int32), np.floor(xx).astype(np.int32)
    y1i, x1i = np.minimum(y0i + 1, W - 1), np.minimum(x0i + 1, W - 1)
    idx = [y0i * W + x0i, y0i * W + x1i, y1i * W + x0i, y1i * W + x1i]
    g = [feat32[:, i] for i in idx]
    dx, dy = xx - x0i, yy - y0i
    w = [(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy]
    ref[0, 0, :, k] = (g[0] * w[0] + g[1] * w[1] + g[2] * w[2] + g[3] * w[3]) * mod32[0, 0, 0, k]

base = OUT_DIR + f"/kc_{H}_{K}_"
feat.tofile(base + "feat.f16")
loc.tofile(base + "loc.f32")
mod.tofile(base + "mod.f16")
ref.astype(np.float32).tofile(base + "ref.f32")
print(f"H={H} K={K}", "feat", feat.shape, feat.nbytes, "loc", loc.shape, loc.nbytes, "mod", mod.shape, mod.nbytes)
print("ref", ref.shape, ref.nbytes, "finite", bool(np.isfinite(ref).all()), "mean %.7f" % float(ref.mean()))
