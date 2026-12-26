"""Operator-form micro tests for LaMa on XE90.

Each test is one small model built from a form that the LaMa rewrite could use.
The point is to learn which forms the device compiler places on the NPU (no
`succ[0]` line in hilog) and computes correctly.

usage: op_micro.py <out_dir> <golden_dir>
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

out_dir, golden_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
os.makedirs(golden_dir, exist_ok=True)
rng = np.random.default_rng(2)
ort.set_default_logger_severity(3)

f32 = lambda a, n: numpy_helper.from_array(np.ascontiguousarray(a, np.float32), n)  # noqa: E731
i64 = lambda a, n: numpy_helper.from_array(np.array(a, np.int64), n)  # noqa: E731


def run(name, nodes, feeds, out_shape, inits=(), out_name="y"):
    inputs = [helper.make_tensor_value_info(k, TensorProto.FLOAT, list(v.shape)) for k, v in feeds.items()]
    graph = helper.make_graph(nodes, name, inputs, [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, list(out_shape))],
                              initializer=list(inits))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-lama-micro")
    onnx.checker.check_model(model)
    onnx.save(model, os.path.join(out_dir, name + ".onnx"))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    outs = sess.run(None, feeds)
    order = [i.name for i in model.graph.input]
    for k, key in enumerate(order):
        np.ascontiguousarray(feeds[key], np.float32).tofile(os.path.join(golden_dir, "%s.in%d.bin" % (name, k)))
    outs[0].astype(np.float32).tofile(os.path.join(golden_dir, "%s.gold0.bin" % name))
    print(name, [list(o.shape) for o in outs])


C, H, W, F = 192, 96, 96, 49
x4 = rng.normal(0, 1, (1, C, H, W)).astype(np.float32)        # [1,C,H,W]
x4f = rng.normal(0, 1, (1, C, H, F)).astype(np.float32)       # [1,C,H,F] like the W-FFT output
N = lambda *shape: helper.make_node  # noqa: E731

# 1. MatMul forms
# (a matrix on the left with fewer batch dims than the right operand is rejected by ONNX Runtime shape
#  inference, so the rewrite only uses right-multiplication: x[..., K] @ M[K, N])
Wm = rng.normal(0, 0.1, (F, F)).astype(np.float32)
run("mm_2d", [helper.make_node("MatMul", ["a", "w"], ["y"])], {"a": x4f.reshape(C * H, F)}, (C * H, F), [f32(Wm, "w")])
run("mm_3d_2d", [helper.make_node("MatMul", ["a", "w"], ["y"])], {"a": x4f.reshape(C, H, F)}, (C, H, F), [f32(Wm, "w")])
run("mm_4d_2d", [helper.make_node("MatMul", ["a", "w"], ["y"])], {"a": x4f}, (1, C, H, F), [f32(Wm, "w")])
run("mm_3d_3d", [helper.make_node("MatMul", ["a", "b"], ["y"])],
    {"a": x4f.reshape(C, H, F), "b": rng.normal(0, 0.1, (C, F, F)).astype(np.float32)}, (C, H, F))
run("mm_3d_1_3d", [helper.make_node("MatMul", ["a", "b"], ["y"])],
    {"a": x4f.reshape(C, 1, H, F)[:, 0], "b": rng.normal(0, 0.1, (1, F, F)).astype(np.float32)}, (C, H, F))
run("mm_4d_4d_bcast", [helper.make_node("MatMul", ["a", "b"], ["y"])],
    {"a": x4f.reshape(1, C, H, F), "b": rng.normal(0, 0.1, (C, 1, F, F)).astype(np.float32)}, (1, C, H, F))

# 2. elementwise broadcasts
run("mul_last", [helper.make_node("Mul", ["a", "s"], ["y"])], {"a": x4f, "s": rng.normal(0, 1, (F,)).astype(np.float32)}, (1, C, H, F))
run("mul_chan", [helper.make_node("Mul", ["a", "s"], ["y"])], {"a": x4f, "s": rng.normal(0, 1, (1, C, 1, 1)).astype(np.float32)}, (1, C, H, F))
run("div_scalar", [helper.make_node("Div", ["a", "s"], ["y"])], {"a": x4f, "s": np.array(7.0, np.float32)}, (1, C, H, F))

# 3. transposes
run("t_0213", [helper.make_node("Transpose", ["a"], ["y"], perm=[0, 2, 1, 3])], {"a": x4}, (1, H, C, W))
run("t_0312", [helper.make_node("Transpose", ["a"], ["y"], perm=[0, 3, 1, 2])], {"a": x4}, (1, W, C, H))
run("t_3210", [helper.make_node("Transpose", ["a"], ["y"], perm=[3, 2, 1, 0])], {"a": x4}, (W, H, C, 1))
run("t_2301", [helper.make_node("Transpose", ["a"], ["y"], perm=[2, 3, 0, 1])], {"a": x4f}, (H, F, 1, C))

# 4. slices: contiguous, step 2, negative step, and the reshape alternatives
run("slice_contig", [helper.make_node("Slice", ["a", "st", "en", "ax"], ["y"])], {"a": x4}, (1, 64, H, W),
    [i64([0], "st"), i64([64], "en"), i64([1], "ax")])
run("slice_step2", [helper.make_node("Slice", ["a", "st", "en", "ax", "sp"], ["y"])], {"a": x4}, (1, 96, H, W),
    [i64([0], "st"), i64([C], "en"), i64([1], "ax"), i64([2], "sp")])
run("slice_flip", [helper.make_node("Slice", ["a", "st", "en", "ax", "sp"], ["y"])], {"a": x4}, (1, C, H, W),
    [i64([-1], "st"), i64([-(2**63)], "en"), i64([3], "ax"), i64([-1], "sp")])
run("slice_axis1_of5d", [helper.make_node("Reshape", ["a", "s1"], ["r"]), helper.make_node("Slice", ["r", "st", "en", "ax"], ["y"])],
    {"a": x4}, (1, 96, H, W), [i64([1, 2, C // 2, H, W], "s1"), i64([0], "st"), i64([1], "en"), i64([1], "ax")])
run("gather_flip", [helper.make_node("Gather", ["a", "idx"], ["y"], axis=3)], {"a": x4}, (1, C, H, W), [i64(list(range(W - 1, -1, -1)), "idx")])
run("mm_flip", [helper.make_node("Reshape", ["a", "s1"], ["r"]), helper.make_node("MatMul", ["r", "j"], ["m"]),
                helper.make_node("Reshape", ["m", "s2"], ["y"])], {"a": x4}, (1, C, H, W),
    [i64([C * H, W], "s1"), f32(np.eye(W, dtype=np.float32)[:, ::-1], "j"), i64([1, C, H, W], "s2")])

# 5. conv forms
wconv = rng.normal(0, 0.05, (64, C, 1, 1)).astype(np.float32)
run("conv1x1", [helper.make_node("Conv", ["a", "w"], ["y"])], {"a": x4}, (1, 64, H, W), [f32(wconv, "w")])
wdw = rng.normal(0, 0.05, (C, 1, 3, 3)).astype(np.float32)
run("conv_dw3", [helper.make_node("Conv", ["a", "w"], ["y"], group=C, pads=[1, 1, 1, 1])], {"a": x4}, (1, C, H, W), [f32(wdw, "w")])

# 6. misc
run("pad_reflect", [helper.make_node("Pad", ["a", "pads"], ["y"], mode="reflect")], {"a": x4f}, (1, C, H, F + 2), [i64([0, 0, 0, 1, 0, 0, 0, 1], "pads")])
run("concat_axis1", [helper.make_node("Concat", ["a", "b"], ["y"], axis=1)], {"a": x4f, "b": x4f}, (1, 2 * C, H, F))
run("unsqueeze_squeeze", [helper.make_node("Unsqueeze", ["a", "ax"], ["u"]), helper.make_node("Squeeze", ["u", "ax"], ["y"])],
    {"a": x4f}, (1, C, H, F), [i64([2], "ax")])
run("expand_dims", [helper.make_node("Unsqueeze", ["a", "ax"], ["y"])], {"a": x4f}, (1, C, 1, H, F), [i64([2], "ax")])
