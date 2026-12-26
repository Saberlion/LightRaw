"""Make a natural-image test input for Shake Reduction: a centre crop of a
photo, scaled to [-1, 1], plus the ORT reference output.
usage: natural_input.py <image> <golden_dir>"""
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

img = Image.open(sys.argv[1]).convert("RGB")
w, h = img.size
side = min(w, h, 1536)
left, top = (w - side) // 2, (h - side) // 2
crop = img.crop((left, top, left + side, top + side)).resize((768, 768), Image.BICUBIC)
a = np.asarray(crop, np.float32) / 255.0  # the app feeds gamma-encoded pixels in [0, 1]
patches = []
for y in (0, 384):
    for x in (0, 384):
        patches.append(a[y:y + 384, x:x + 384].transpose(2, 0, 1)[None])
x = np.concatenate(patches)  # [4, 3, 384, 384]
ort.set_default_logger_severity(3)
sess = ort.InferenceSession(sys.argv[3], providers=["CPUExecutionProvider"]) if len(sys.argv) > 3 else None
for i in range(4):
    xi = x[i:i + 1].astype(np.float32)
    xi.tofile("%s/nat_input_%d.bin" % (sys.argv[2], i))
    if sess:
        sess.run(None, {"input": xi})[0].tofile("%s/nat_golden_%d.bin" % (sys.argv[2], i))
print("wrote 4 natural patches", x.shape)
