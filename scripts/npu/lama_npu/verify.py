"""Run two LaMa models on the same random inputs and compare the outputs.
usage: verify.py <reference.onnx> <candidate.onnx> [seed] [out_dir]
With out_dir the inputs and the reference output are written there as
input.bin / mask.bin / golden_0.bin for a device run."""
import os
import sys

import numpy as np
import onnxruntime as ort

ref_path, new_path = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
out_dir = sys.argv[4] if len(sys.argv) > 4 else None
rng = np.random.default_rng(seed)
image = rng.uniform(0, 1, (1, 3, 768, 768)).astype(np.float32)
mask = (rng.uniform(0, 1, (1, 1, 768, 768)) > 0.6).astype(np.float32)
ort.set_default_logger_severity(3)


def run(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    feeds = {}
    for name in names:
        n = int(np.prod(sess.get_inputs()[names.index(name)].shape))
        feeds[name] = image if n == image.size else mask
    return sess.run(None, feeds)[0]


ref = run(ref_path).astype(np.float64)
new = run(new_path).astype(np.float64)
cos = float(ref.ravel() @ new.ravel() / (np.linalg.norm(ref.ravel()) * np.linalg.norm(new.ravel()) + 1e-30))
print("vs reference: cos %.8f maxdiff %.5f mean|d| %.6f NaN %d" % (cos, float(np.abs(ref - new).max()), float(np.abs(ref - new).mean()), int((~np.isfinite(new)).sum())))
if out_dir:
    os.makedirs(out_dir, exist_ok=True)
    image.tofile(os.path.join(out_dir, "input.bin"))
    mask.tofile(os.path.join(out_dir, "mask.bin"))
    ref.astype(np.float32).tofile(os.path.join(out_dir, "golden_0.bin"))
    print("wrote inputs and reference to", out_dir)
