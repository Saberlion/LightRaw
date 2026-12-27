"""Emit a single-op DeformableSample ONNX model for one (Hp, K) shape (4-D interface).

usage: python deform_sample_kernel_onnx.py Hp K H [output_dir]
  feat [1,64,Hp,Hp] f16, loc [1,2K,H,H] f32 (channel k*2+c: y then x), mod [1,K,H,H] f16
  -> out [1,64*K,H,H] f16 (channel c*K + k)
"""
import sys
import onnx
from onnx import TensorProto, helper

Hp = int(sys.argv[1])
K = int(sys.argv[2])
H = int(sys.argv[3])
OUT_DIR = sys.argv[4] if len(sys.argv) > 4 else "/home/w/cann92/work/birefnet"

inputs = [
    helper.make_tensor_value_info("feat", TensorProto.FLOAT16, [1, 64, Hp, Hp]),
    helper.make_tensor_value_info("loc", TensorProto.FLOAT, [1, 2 * K, H, H]),
    helper.make_tensor_value_info("mod", TensorProto.FLOAT16, [1, K, H, H]),
]
out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 64 * K, H, H])
node = helper.make_node("DeformableSample", ["feat", "loc", "mod"], ["out"], name="deformable_sample")
graph = helper.make_graph([node], "deformable_sample", inputs, [out])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], producer_name="lightraw-deform-kernel")
model.ir_version = 9
path = f"{OUT_DIR}/deform_{Hp}_{K}.onnx"
onnx.save(model, path)
print(path)
