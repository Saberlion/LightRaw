"""Emit a single-op DeformableSample ONNX model for one (H, K) shape.

usage: python make_kernel_onnx.py H K [output_dir]
  feat [1,64,H,H] f16, loc [1,1,K,2,H,H] f32, mod [1,1,1,K,H,H] f16
  -> out [1,1,64,K,H,H] f16
"""
import sys
import onnx
from onnx import TensorProto, helper

H = int(sys.argv[1])
K = int(sys.argv[2])
OUT_DIR = sys.argv[3] if len(sys.argv) > 3 else "/home/w/cann92/work/birefnet"

inputs = [
    helper.make_tensor_value_info("feat", TensorProto.FLOAT16, [1, 64, H, H]),
    helper.make_tensor_value_info("loc", TensorProto.FLOAT, [1, 1, K, 2, H, H]),
    helper.make_tensor_value_info("mod", TensorProto.FLOAT16, [1, 1, 1, K, H, H]),
]
out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 1, 64, K, H, H])
node = helper.make_node("DeformableSample", ["feat", "loc", "mod"], ["out"], name="deformable_sample")
graph = helper.make_graph([node], "deformable_sample", inputs, [out])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], producer_name="lightraw-deform-kernel")
model.ir_version = 9
path = f"{OUT_DIR}/deform_{H}_{K}.onnx"
onnx.save(model, path)
print(path)
