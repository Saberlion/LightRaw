"""Micro-model: 4-D GridSample on X90, with K folded into output height.
Creates ONNX, exact f32 inputs and an onnxruntime reference.
usage: make_gridsample_micro.py <out_dir>
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
C, Hp, K, H, W = 4, 8, 2, 3, 6
rng = np.random.default_rng(20261228)
feat = rng.standard_normal((1, C, Hp, Hp), dtype=np.float32)
# K * H output rows: coordinates in padded-feature pixel units, normalized with align_corners=True.
yx = np.empty((K, H, W, 2), dtype=np.float32)
yx[..., 0] = rng.uniform(0.0, Hp - 1.0, (K, H, W))  # x
yx[..., 1] = rng.uniform(0.0, Hp - 1.0, (K, H, W))  # y
grid = yx.reshape(1, K * H, W, 2).copy()
grid[..., 0] = 2.0 * grid[..., 0] / (Hp - 1.0) - 1.0
grid[..., 1] = 2.0 * grid[..., 1] / (Hp - 1.0) - 1.0
node = helper.make_node("GridSample", ["feat", "grid"], ["out"], name="grid_sample",
                        mode="bilinear", padding_mode="zeros", align_corners=1)
graph = helper.make_graph([node], "grid_sample_micro", [
    helper.make_tensor_value_info("feat", TensorProto.FLOAT, [1, C, Hp, Hp]),
    helper.make_tensor_value_info("grid", TensorProto.FLOAT, [1, K * H, W, 2]),
], [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, C, K * H, W])])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], producer_name="lightraw-gridsample-micro")
model.ir_version = 8
onnx.save(model, os.path.join(out, "gridsample_micro.onnx"))
feat.tofile(os.path.join(out, "feat.f32"))
grid.tofile(os.path.join(out, "grid.f32"))
opt = ort.SessionOptions()
opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(model.SerializeToString(), opt, providers=["CPUExecutionProvider"])
ref = sess.run(["out"], {"feat": feat, "grid": grid})[0]
ref.tofile(os.path.join(out, "ref.f32"))
print("shapes", feat.shape, grid.shape, ref.shape, "finite", bool(np.isfinite(ref).all()))
