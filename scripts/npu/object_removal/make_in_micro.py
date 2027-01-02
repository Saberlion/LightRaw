"""Micro-benchmark one large OSOR-UNet InstanceNorm: current avgpool decomposition
vs native LayerNorm, against CPU ORT, to test the fp16 variance-overflow hypothesis.

usage: make_in_micro.py <out_dir>
Writes in.f32, ref.f32, in_orig.onnx (InstanceNormalization), and prints shapes.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
N, C = 1, 32
L = int(sys.argv[2]) if len(sys.argv) > 2 else 276480
rng = np.random.default_rng(16)
x = (rng.standard_normal((N, C, L)) * 1.0).astype(np.float32)
scale = (rng.standard_normal(C) * 0.5 + 1.0).astype(np.float32)
bias = (rng.standard_normal(C) * 0.1).astype(np.float32)
x.tofile(out / "in.f32")
node = helper.make_node("InstanceNormalization", ["x", "scale", "bias"], ["y"], epsilon=1e-5)
g = helper.make_graph(
    [node], "in_micro",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [N, C, L])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [N, C, L])],
    [numpy_helper.from_array(scale, "scale"), numpy_helper.from_array(bias, "bias")],
)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
onnx.save(m, out / "in_orig.onnx")
import onnxruntime as ort
s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
ref = s.run(None, {"x": x})[0]
ref.tofile(out / "ref.f32")
print("IN micro", [N, C, L], "ref min/max/mean", float(ref.min()), float(ref.max()), float(ref.mean()),
      "naninf", int(np.count_nonzero(~np.isfinite(ref))))
