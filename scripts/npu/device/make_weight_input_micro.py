"""Create a minimal MatMul whose right-hand weight is a graph input, not a constant.

usage: make_weight_input_micro.py <output_dir>
Also writes the two runtime inputs and the fp32 reference output.
"""
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(57)
x = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
w = (rng.standard_normal((128, 32)) * 0.03).astype(np.float32)
graph = helper.make_graph(
    [helper.make_node("MatMul", ["x", "w"], ["y"])],
    "weight_as_input",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [64, 128]),
     helper.make_tensor_value_info("w", TensorProto.FLOAT, [128, 32])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [64, 32])],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
onnx.save(model, out / "weight_input.onnx")
x.tofile(out / "x.f32")
w.tofile(out / "w.f32")
ref = x @ w
ref.tofile(out / "ref.f32")
print(f"wrote {out}: x={x.shape} w={w.shape} ref={ref.shape}")
