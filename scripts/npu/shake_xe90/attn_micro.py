"""Micro tests for the operators of the Shake decoder attention on XE90.

usage: attn_micro.py <shake_4d.onnx> <out_dir> <golden_dir>
Writes one .onnx per test plus <test>.in.bin / <test>.gold.bin:
  mm4d     MatMul [1,384,144,64] @ W[64,40]            (4-D batched, constant right operand)
  mm3d     the same as [384,144,64] @ W[64,40]          (3-D batched)
  mulbig   elementwise product of two [1,384,144,40] tensors with values up to +-90
  window   the windowing chain Reshape/Transpose/Reshape/Transpose/Reshape of q
  ln_big   LayerNormalization over the last axis of [1,96,96,384] with inputs up to +-3500
  block    the decoder block decoder_level3.0 extracted as its own model
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

src, out_dir, golden_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
rng = np.random.default_rng(1)
ort.set_default_logger_severity(3)


def save(name, nodes, inputs, outputs, inits=()):
    graph = helper.make_graph(nodes, name, inputs, outputs, initializer=list(inits))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-shake-micro")
    onnx.checker.check_model(model)
    onnx.save(model, os.path.join(out_dir, name + ".onnx"))
    return model


def check(name, model, feeds):
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    values = [feeds[i.name] for i in model.graph.input]
    outs = sess.run(None, {i.name: feeds[i.name] for i in model.graph.input})
    for k, i in enumerate(model.graph.input):
        np.ascontiguousarray(feeds[i.name], np.float32).tofile(os.path.join(golden_dir, "%s.in%d.bin" % (name, k)))
    for k, o in enumerate(outs):
        o.astype(np.float32).tofile(os.path.join(golden_dir, "%s.gold%d.bin" % (name, k)))
    print(name, "ok", [list(o.shape) for o in outs])


f32 = lambda a, n: numpy_helper.from_array(np.ascontiguousarray(a, np.float32), n)  # noqa: E731
i64 = lambda a, n: numpy_helper.from_array(np.array(a, np.int64), n)  # noqa: E731

# ---- mm4d / mm3d ----
W = rng.normal(0, 0.3, (64, 40)).astype(np.float32)
x = rng.normal(0, 20, (1, 384, 144, 64)).astype(np.float32)  # values like q/k spectra
m = save("mm4d", [helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")],
         [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 384, 144, 64])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 384, 144, 40])], [f32(W, "w")])
check("mm4d", m, {"x": x})
m = save("mm3d", [helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")],
         [helper.make_tensor_value_info("x", TensorProto.FLOAT, [384, 144, 64])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, [384, 144, 40])], [f32(W, "w")])
check("mm3d", m, {"x": x[0]})

# ---- mulbig ----
a = rng.uniform(-90, 90, (1, 384, 144, 40)).astype(np.float32)
b = rng.uniform(-90, 90, (1, 384, 144, 40)).astype(np.float32)
m = save("mulbig", [helper.make_node("Mul", ["a", "b"], ["y"], name="mul")],
         [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 384, 144, 40]), helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 384, 144, 40])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 384, 144, 40])])
check("mulbig", m, {"a": a, "b": b})

# ---- window (q path of the decoder block) ----
q = rng.normal(0, 30, (1, 384, 96, 96)).astype(np.float32)
nodes = [
    helper.make_node("Reshape", ["x", "s0"], ["t0"]), helper.make_node("Transpose", ["t0"], ["t1"], perm=[0, 1, 3, 2]),
    helper.make_node("Reshape", ["t1", "s2"], ["t2"]), helper.make_node("Transpose", ["t2"], ["t3"], perm=[0, 2, 1]),
    helper.make_node("Reshape", ["t3", "s4"], ["y"]),
]
m = save("window", nodes, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 384, 96, 96])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 384, 144, 64])],
         [i64([384, 12, 8, 96], "s0"), i64([55296, 8, 8], "s2"), i64([1, 384, 144, 64], "s4")])
check("window", m, {"x": q})

# ---- ln_big ----
big = rng.normal(0, 1500, (1, 384, 96, 96)).astype(np.float32)  # NCHW like the block output
w = rng.normal(0, 0.5, (384,)).astype(np.float32)
bb = rng.normal(0, 0.5, (384,)).astype(np.float32)
nodes = [helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 3, 1]),
         helper.make_node("LayerNormalization", ["t", "w", "b"], ["n"], axis=-1, epsilon=1e-5),
         helper.make_node("Transpose", ["n"], ["y"], perm=[0, 3, 1, 2])]
m = save("ln_big", nodes, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 384, 96, 96])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 384, 96, 96])], [f32(w, "w"), f32(bb, "b")])
check("ln_big", m, {"x": big})

# ---- block: the decoder block as a model, fed with its real input ----
model = onnx.load(src)
block = "/decoder_level3/decoder_level3.0/"
first = next(n for n in model.graph.node if n.name == block + "norm1/ReduceMean_ln_t1")
last = next(n for n in model.graph.node if n.name == block + "Add")
x_name = first.input[0]
onnx.utils.extract_model(src, os.path.join(out_dir, "block.onnx"), [x_name], [last.output[0]], check_model=False)
blk = onnx.load(os.path.join(out_dir, "block.onnx"))
blk.graph.input[0].name = "x"
for n in blk.graph.node:
    for k, i in enumerate(n.input):
        if i == x_name:
            n.input[k] = "x"
onnx.save(blk, os.path.join(out_dir, "block.onnx"))
full = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
patch = np.fromfile(os.path.join(golden_dir, "nat_input_0.bin"), np.float32).reshape(1, 3, 384, 384)
probe = onnx.load(src)
probe.graph.output.append(helper.make_tensor_value_info(x_name, TensorProto.FLOAT, None))
px = onnx.load(os.path.join(out_dir, "block.onnx"))
# run the full model to get the block's real input
probe.graph.output.append(helper.make_tensor_value_info(last.output[0], TensorProto.FLOAT, None))
tmp = os.path.join(out_dir, "full_probe.onnx")
onnx.save(probe, tmp)
outs = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"]).run(None, {"input": patch})
x_block, y_block = outs[1], outs[2]
np.ascontiguousarray(x_block, np.float32).tofile(os.path.join(golden_dir, "block.in0.bin"))
np.ascontiguousarray(y_block, np.float32).tofile(os.path.join(golden_dir, "block.gold0.bin"))
print("block input range %.1f..%.1f output range %.1f..%.1f" % (x_block.min(), x_block.max(), y_block.min(), y_block.max()))
