"""Natural-image test input for LaMa: a photo crop in [0, 1] plus a blob mask,
with the ORT reference output of the stock-structure static model.
usage: natural_input.py <image> <reference.onnx> <out_dir>"""
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

img = Image.open(sys.argv[1]).convert("RGB")
w, h = img.size
side = min(w, h)
crop = img.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)).resize((768, 768), Image.BICUBIC)
image = (np.asarray(crop, np.float32) / 255.0).transpose(2, 0, 1)[None].astype(np.float32)
rng = np.random.default_rng(7)
yy, xx = np.mgrid[0:768, 0:768]
mask = np.zeros((768, 768), np.float32)
for cx, cy, r in ((300, 380, 90), (520, 260, 60)):
    mask += ((yy - cy) ** 2 + (xx - cx) ** 2 < r * r).astype(np.float32)
mask = np.clip(mask, 0, 1)[None, None].astype(np.float32)
ort.set_default_logger_severity(3)
sess = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"])
feeds = {i.name: (mask if "mask" in i.name else image) for i in sess.get_inputs()}
out = sess.run(None, feeds)[0]
image.tofile(sys.argv[3] + "/input.bin")
mask.tofile(sys.argv[3] + "/mask.bin")
out.astype(np.float32).tofile(sys.argv[3] + "/golden_0.bin")
print("natural input written; mask %.1f%% reference range %.2f..%.2f mean %.2f" % (100 * mask.mean(), out.min(), out.max(), out.mean()))
