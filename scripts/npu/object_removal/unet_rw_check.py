"""Numeric equivalence of the rewritten OSOR UNet against the original q8 ONNX.

Original (osor_sdxl_unet_q8.onnx): one fp32 input `input` [1,9,96,96], DequantizeLinear
weights.  Rewritten (unet_rw3.onnx): fp16 weights already folded, plus three extra
graph inputs that were constants in the original:
    pe          [1,77,2048]  (cross-attention context)
    _to_copy_1  [1,320]      (time embedding)
    _to_copy_3  [1,2816]     (time + text embedding for add_embedding)

Both are run with onnxruntime CPU on the same random latent.

usage: unet_rw_check.py <orig.onnx> <rw.onnx> <outdir>
"""
import gc
import os
import sys
import time

import numpy as np
import onnxruntime as ort

orig, rw, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)

rng = np.random.default_rng(0)
x = (rng.standard_normal((1, 9, 96, 96)) * 0.5).astype(np.float32)
x.tofile(os.path.join(outdir, "check_in.f32"))

so = ort.SessionOptions()
so.intra_op_num_threads = 8
t0 = time.time()
sess = ort.InferenceSession(orig, so, providers=["CPUExecutionProvider"])
print("orig loaded in %.1fs; inputs %s" % (time.time() - t0, [i.name for i in sess.get_inputs()]))
t0 = time.time()
out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
print("orig run %.1fs out %s" % (time.time() - t0, out.shape))
out.tofile(os.path.join(outdir, "check_orig.f32"))

sess = None
gc.collect()

t0 = time.time()
sess2 = ort.InferenceSession(rw, so, providers=["CPUExecutionProvider"])
print("rw loaded in %.1fs; inputs %s" % (time.time() - t0, [i.name for i in sess2.get_inputs()]))
import onnx
from onnx import numpy_helper
m = onnx.load(orig, load_external_data=True)
inits = {i.name: i for i in m.graph.initializer}
feeds = {}
for nm in ["pe", "_to_copy_1", "_to_copy_3"]:
    arr = numpy_helper.to_array(inits[nm]).astype(np.float16)
    arr.tofile(os.path.join(outdir, nm + ".f16"))
    feeds[nm] = arr
print("feed shapes:", {k: v.shape for k, v in feeds.items()})
feeds["input"] = x
t0 = time.time()
out2 = sess2.run(None, feeds)[0]
print("rw run %.1fs out %s" % (time.time() - t0, out2.shape))
out2.tofile(os.path.join(outdir, "check_rw.f32"))

a = out.astype(np.float64).ravel()
b = out2.astype(np.float64).ravel()
cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
d = np.abs(a - b)
print("cos %.6f  maxdiff %.4g  mean|d| %.4g  nonfinite %d/%d" % (cos, d.max(), d.mean(),
      int((~np.isfinite(b)).sum()), b.size))
