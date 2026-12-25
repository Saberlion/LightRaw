"""Quality of BiRefNet general-lite at a reduced input resolution.
Runs the stock 1024x1024 model and a re-shaped smaller model (see
birefnet_reshape.py) on the same photos, upsamples the small mask back to
1024x1024 and compares the sigmoid masks.
usage: lowres_quality.py <model_1024.onnx> <model_low.onnx> <low_size> <image...>"""
import sys
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

ref_path, low_path, low = sys.argv[1], sys.argv[2], int(sys.argv[3])
images = sys.argv[4:]
ort.set_default_logger_severity(3)
mean = np.array([0.485, 0.456, 0.406], np.float32)
std = np.array([0.229, 0.224, 0.225], np.float32)


def run(sess, img, size):
    x = np.asarray(img.resize((size, size), Image.BICUBIC).convert("RGB"), np.float32) / 255.0
    x = ((x - mean) / std).transpose(2, 0, 1)[None]
    t0 = time.time()
    logits = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    return 1.0 / (1.0 + np.exp(-logits.astype(np.float64))), time.time() - t0


ref = ort.InferenceSession(ref_path, providers=["CPUExecutionProvider"])
low_sess = ort.InferenceSession(low_path, providers=["CPUExecutionProvider"])
for path in images:
    img = Image.open(path).convert("RGB")
    m_ref, t_ref = run(ref, img, 1024)
    m_low, t_low = run(low_sess, img, low)
    m_ref = m_ref.reshape(1024, 1024)
    up = np.asarray(Image.fromarray(m_low.reshape(low, low).astype(np.float32), mode="F").resize((1024, 1024), Image.BILINEAR), np.float64)
    a, b = m_ref > 0.5, up > 0.5
    iou = float((a & b).sum() / max(1, (a | b).sum()))
    print("%-40s IoU %.4f  agreement %.4f  mean|diff| %.4f  fg %.3f/%.3f  time %.2fs / %.2fs" % (
        path.split("/")[-1], iou, float((a == b).mean()), float(np.abs(m_ref - up).mean()), a.mean(), b.mean(), t_ref, t_low))
