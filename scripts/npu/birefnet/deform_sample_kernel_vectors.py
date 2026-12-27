"""Test vectors for the custom DeformableSample kernel (4-D interface).

feat f16 [1,64,Hp,Hp] (padded feature), mod f16 [1,K,H,H], loc f32 [1,2K,H,H]
with channel k*2+0 = y and k*2+1 = x. The kernel samples a strip of rows around
the output row, so y must stay within +-12 rows of h (K>=25) or +-3 rows
(K<25); x is unrestricted. Reference out [1,64*K,H,H] (channel c*K + k).

usage: python deform_sample_kernel_vectors.py Hp K H [output_dir]
"""
import sys
import numpy as np

Hp = int(sys.argv[1]) if len(sys.argv) > 1 else 38
K = int(sys.argv[2]) if len(sys.argv) > 2 else 49
H = int(sys.argv[3]) if len(sys.argv) > 3 else 32
OUT_DIR = sys.argv[4] if len(sys.argv) > 4 else "/home/w/cann92/work/birefnet"
C = 64
REACH = 12 if K >= 25 else 3
rng = np.random.default_rng(20261227)
PAD = (Hp - H) // 2

feat = rng.standard_normal((1, C, Hp, Hp)).astype(np.float16)
mod = rng.uniform(0.0, 1.0, (1, K, H, H)).astype(np.float16)
hh = np.arange(H)[:, None]
# Coordinates live in the padded frame: the undeformed grid is h + PAD (+- reach).
y = np.clip(hh + PAD + rng.uniform(-float(REACH), float(REACH), (K, H, H)), 0.0, Hp - 1.0)
x = rng.uniform(0.0, Hp - 1.0, (K, H, H))
loc = np.zeros((1, 2 * K, H, H), dtype=np.float32)
loc[0, 0::2] = y
loc[0, 1::2] = x

feat32 = feat.astype(np.float32).reshape(C, Hp * Hp)
mod32 = mod.astype(np.float32)
ref = np.zeros((1, C * K, H, H), dtype=np.float32)
for k in range(K):
    yy = np.clip(loc[0, 2 * k], 0.0, Hp - 1.0)
    xx = np.clip(loc[0, 2 * k + 1], 0.0, Hp - 1.0)
    y0i, x0i = np.floor(yy).astype(np.int32), np.floor(xx).astype(np.int32)
    y1i, x1i = np.minimum(y0i + 1, Hp - 1), np.minimum(x0i + 1, Hp - 1)
    idx = [y0i * Hp + x0i, y0i * Hp + x1i, y1i * Hp + x0i, y1i * Hp + x1i]
    g = [feat32[:, i] for i in idx]
    dx, dy = xx - x0i, yy - y0i
    w = [(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy]
    ref[0, k::K] = ((g[0] * w[0] + g[1] * w[1] + g[2] * w[2] + g[3] * w[3]) * mod32[0, k])[None]

base = OUT_DIR + f"/kc_{Hp}_{K}_{H}_"
feat.tofile(base + "feat.f16")
loc.tofile(base + "loc.f32")
mod.tofile(base + "mod.f16")
ref.astype(np.float32).tofile(base + "ref.f32")
print(f"Hp={Hp} K={K} H={H} feat", feat.shape, feat.nbytes, "loc", loc.shape, loc.nbytes, "mod", mod.shape, mod.nbytes)
print("ref", ref.shape, ref.nbytes, "finite", bool(np.isfinite(ref).all()), "mean %.7f" % float(ref.mean()))
