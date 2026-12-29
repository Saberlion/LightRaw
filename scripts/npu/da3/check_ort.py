"""Compare the rebuilt DA3 graph with the original quantized ONNX in ORT.
usage: da3_cmp.py <orig_q8.onnx> <new.onnx> [seed]"""
import sys

import numpy as np
import onnxruntime as ort

a_path, b_path = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ort.set_default_logger_severity(3)
rng = np.random.default_rng(seed)
x = (rng.standard_normal((1, 3, 518, 518)).astype(np.float32) * 0.5)
sa = ort.InferenceSession(a_path, providers=["CPUExecutionProvider"])
sb = ort.InferenceSession(b_path, providers=["CPUExecutionProvider"])
oa = sa.run(None, {"image": x})
ob = sb.run(None, {"image": x})
for i, (a, b) in enumerate(zip(oa, ob)):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    d = np.abs(a - b)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    print(f"out[{i}] shape {oa[i].shape}: maxdiff {d.max():.5g}  meanabs {d.mean():.5g}  cos {cos:.9f}  NaN {(~np.isfinite(b)).sum()}")
print("input range", float(x.min()), float(x.max()))
