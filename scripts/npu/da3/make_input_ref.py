"""Build a natural 518x518 input for DepthAnything3 and the ORT reference outputs
from the original quantized ONNX.
usage: make_input_ref.py <promo image> <orig q8.onnx> <out dir>
Writes da3_nat.f32 (input) and da3_ref_0.f32 / da3_ref_1.f32 (depth / sky)."""
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

img_path, q8_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
img = Image.open(img_path).convert("RGB")
w, h = img.size
s = min(w, h)
l, t = (w - s) // 2, (h - s) // 2
img = img.crop((l, t, l + s, t + s)).resize((518, 518), Image.BICUBIC)
a = np.asarray(img, np.float32) / 255.0
x = ((a - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
np.ascontiguousarray(x).tofile(os.path.join(out, "da3_nat.f32"))
print("input", x.shape, float(x.min()), float(x.max()))
ort.set_default_logger_severity(3)
sess = ort.InferenceSession(q8_path, providers=["CPUExecutionProvider"])
ref = sess.run(None, {"image": x})
for i, r in enumerate(ref):
    r.astype(np.float32).tofile(os.path.join(out, f"da3_ref_{i}.f32"))
    print(f"ref[{i}] {r.shape} mean {r.mean():.4f} min {r.min():.4f} max {r.max():.4f}")
