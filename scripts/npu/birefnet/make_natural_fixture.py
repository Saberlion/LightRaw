"""Build the default input / reference pair used by run_birefnet_chain_x90.ps1 and
kernel_iso_test.sh:

  <out_dir>/natural1024.f32         1024x1024 photo, ImageNet-normalised, NCHW f32
  <out_dir>/x90/out_nat_f32.0.bin   output of the original birefnet_general_lite.onnx
                                    (ONNX Runtime on the host) for that input

The preprocessing is the one in lowres_quality.py (bicubic resize, /255, mean/std).
usage: make_natural_fixture.py <birefnet_general_lite.onnx> <photo.jpg> <out_dir>
"""
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

ort.set_default_logger_severity(3)
model, photo, out = sys.argv[1:4]
mean = np.array([0.485, 0.456, 0.406], np.float32)
std = np.array([0.229, 0.224, 0.225], np.float32)

img = Image.open(photo).convert("RGB")
x = np.asarray(img.resize((1024, 1024), Image.BICUBIC), np.float32) / 255.0
x = ((x - mean) / std).transpose(2, 0, 1)[None]
os.makedirs(os.path.join(out, "x90"), exist_ok=True)
x.tofile(os.path.join(out, "natural1024.f32"))

sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
y = np.ascontiguousarray(sess.run(None, {sess.get_inputs()[0].name: x})[0], np.float32)
y.tofile(os.path.join(out, "x90", "out_nat_f32.0.bin"))
print("input", x.shape, x.dtype, "-> output", y.shape, y.dtype,
      "range %.3f..%.3f" % (float(y.min()), float(y.max())), "nonfinite", int((~np.isfinite(y)).sum()))
