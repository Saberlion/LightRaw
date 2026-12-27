"""BiRefNet DeformableSample block rewritten with standard ONNX operators only.

Replaces the custom DeformableSample kernel / GatherND chain with per-offset
Slice + Floor + Gather(axis=1) + bilinear weights, using <=4-D tensors only.
Every tensor stays at rank <= 4: a 6-D variant was verified wrong on X90
(docs/npu/evidence/birefnet_npu_model_validation_2026-12-27.txt).

Shapes: feat [C,H,W], loc [K,2,H,W], mod [K,H,W] -> out [K,C,H,W].
Emits the ONNX graph plus seeded inputs and a numpy reference:
  python deform_sample_gather_poc.py [output_dir]
"""
import sys

import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/home/w/cann92/work/birefnet"

H = W = 32
K = 49
C = 64
HW = H * W

nodes, inits = [], []


def const(name, dtype, vals):
    inits.append(numpy_helper.from_array(np.asarray(vals, dtype=dtype), name))
    return name


f32 = lambda n, v: const(n, np.float32, v)
i32 = lambda n, v: const(n, np.int32, v)
i64 = lambda n, v: const(n, np.int64, v)

one_f = f32("one_f", 1.0)
one_i = i32("one_i", 1)
wp_i = i32("wp_i", W)
max_f = f32("max_f", float(W - 1))
hw_shape = i64("hw_shape", [H, W])
feat_flat_shape = i64("feat_flat_shape", [C, HW])
kchW = i64("kchW", [1, C, H, W])

feat = helper.make_tensor_value_info("feat", TensorProto.FLOAT, [C, H, W])
loc = helper.make_tensor_value_info("loc", TensorProto.FLOAT, [K, 2, H, W])
mod = helper.make_tensor_value_info("mod", TensorProto.FLOAT, [K, H, W])
out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [K, C, H, W])

nodes.append(helper.make_node("Reshape", ["feat", feat_flat_shape], ["feat_flat"], name="feat_flat"))

outs = []
for k in range(K):
    p = f"k{k}_"
    y, x, mk = p + "y", p + "x", p + "mod"
    nodes += [
        helper.make_node("Slice", ["loc", i32(p + "ys", [k, 0]), i32(p + "ye", [k + 1, 1]), i32(p + "ya", [0, 1])], [p + "yslice"], name=p + "yslice"),
        helper.make_node("Reshape", [p + "yslice", hw_shape], [y], name=p + "y_reshape"),
        helper.make_node("Slice", ["loc", i32(p + "xs", [k, 1]), i32(p + "xe", [k + 1, 2]), i32(p + "xa", [0, 1])], [p + "xslice"], name=p + "xslice"),
        helper.make_node("Reshape", [p + "xslice", hw_shape], [x], name=p + "x_reshape"),
        helper.make_node("Slice", ["mod", i32(p + "ms", [k]), i32(p + "me", [k + 1]), i32(p + "ma", [0])], [p + "mslice"], name=p + "mslice"),
        helper.make_node("Reshape", [p + "mslice", hw_shape], [mk], name=p + "mod_reshape"),
    ]
    y0f, x0f, y0i, x0i = p + "y0f", p + "x0f", p + "y0i", p + "x0i"
    nodes += [
        helper.make_node("Floor", [y], [y0f], name=p + "y_floor"),
        helper.make_node("Floor", [x], [x0f], name=p + "x_floor"),
        helper.make_node("Cast", [y0f], [y0i], name=p + "y_cast_i", to=TensorProto.INT32),
        helper.make_node("Cast", [x0f], [x0i], name=p + "x_cast_i", to=TensorProto.INT32),
    ]
    y1i, x1i = p + "y1i", p + "x1i"
    nodes += [
        helper.make_node("Add", [y0i, one_i], [p + "y1raw"], name=p + "y1add"),
        helper.make_node("Cast", [p + "y1raw"], [p + "y1rawf"], name=p + "y1raw_cast", to=TensorProto.FLOAT),
        helper.make_node("Relu", [p + "y1rawf"], [p + "y1relu"], name=p + "y1relu"),
        helper.make_node("Sub", [p + "y1rawf", max_f], [p + "y1sub31"], name=p + "y1sub31"),
        helper.make_node("Relu", [p + "y1sub31"], [p + "y1relu31"], name=p + "y1relu31"),
        helper.make_node("Sub", [p + "y1relu", p + "y1relu31"], [p + "y1clampf"], name=p + "y1clampf"),
        helper.make_node("Cast", [p + "y1clampf"], [y1i], name=p + "y1clamp_cast", to=TensorProto.INT32),
        helper.make_node("Add", [x0i, one_i], [p + "x1raw"], name=p + "x1add"),
        helper.make_node("Cast", [p + "x1raw"], [p + "x1rawf"], name=p + "x1raw_cast", to=TensorProto.FLOAT),
        helper.make_node("Relu", [p + "x1rawf"], [p + "x1relu"], name=p + "x1relu"),
        helper.make_node("Sub", [p + "x1rawf", max_f], [p + "x1sub31"], name=p + "x1sub31"),
        helper.make_node("Relu", [p + "x1sub31"], [p + "x1relu31"], name=p + "x1relu31"),
        helper.make_node("Sub", [p + "x1relu", p + "x1relu31"], [p + "x1clampf"], name=p + "x1clampf"),
        helper.make_node("Cast", [p + "x1clampf"], [x1i], name=p + "x1clamp_cast", to=TensorProto.INT32),
    ]
    idxs = []
    for suffix, yy, xx in [("00", y0i, x0i), ("01", y0i, x1i), ("10", y1i, x0i), ("11", y1i, x1i)]:
        mul, idx = p + "m" + suffix, p + "idx" + suffix
        nodes += [
            helper.make_node("Mul", [yy, wp_i], [mul], name=p + "ymul" + suffix),
            helper.make_node("Add", [mul, xx], [idx], name=p + "idxadd" + suffix),
        ]
        idxs.append(idx)
    gathers = []
    for suffix, idx in zip(["00", "01", "10", "11"], idxs):
        g = p + "g" + suffix
        nodes.append(helper.make_node("Gather", ["feat_flat", idx], [g], name=p + "gather" + suffix, axis=1))
        gathers.append(g)
    dx, dy = p + "dx", p + "dy"
    nodes += [
        helper.make_node("Sub", [x, x0f], [dx], name=p + "dx_sub"),
        helper.make_node("Sub", [y, y0f], [dy], name=p + "dy_sub"),
    ]
    weights = []
    for suffix, xx, yy in [("00", dx, dy), ("01", dx, dy), ("10", dx, dy), ("11", dx, dy)]:
        if suffix in ("00", "10"):
            nodes.append(helper.make_node("Sub", [one_f, xx], [p + "onex" + suffix], name=p + "onex" + suffix))
            xx = p + "onex" + suffix
        if suffix in ("00", "01"):
            nodes.append(helper.make_node("Sub", [one_f, yy], [p + "oney" + suffix], name=p + "oney" + suffix))
            yy = p + "oney" + suffix
        w_name = p + "w" + suffix
        nodes.append(helper.make_node("Mul", [xx, yy], [w_name], name=w_name))
        weights.append(w_name)
    sampled = []
    for g, w in zip(gathers, weights):
        s = p + "s" + str(len(sampled))
        nodes.append(helper.make_node("Mul", [g, w], [s], name=s))
        sampled.append(s)
    nodes += [
        helper.make_node("Add", [sampled[0], sampled[1]], [p + "sum01"], name=p + "sum01"),
        helper.make_node("Add", [sampled[2], sampled[3]], [p + "sum23"], name=p + "sum23"),
        helper.make_node("Add", [p + "sum01", p + "sum23"], [p + "sum"], name=p + "sum"),
        helper.make_node("Mul", [p + "sum", mk], [p + "outk"], name=p + "outk"),
        helper.make_node("Reshape", [p + "outk", kchW], [p + "outkr"], name=p + "outk_reshape"),
    ]
    outs.append(p + "outkr")

nodes.append(helper.make_node("Concat", outs, ["out"], name="out_concat", axis=0))
graph = helper.make_graph(nodes, "deform_sample_gather_v2", [feat, loc, mod], [out], initializer=inits)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-deform-gather-poc-v2")
model.ir_version = 9
onnx.checker.check_model(model)
onnx.save(model, OUT_DIR + "/deform_sample_gather_v2.onnx")

# ---- reference data (same seed / value sequence as v1) ----
rng = np.random.default_rng(20261227)
feat_np = rng.standard_normal((C, H, W)).astype(np.float32)
loc_np = rng.uniform(0.0, W - 1.0, (K, 2, H, W)).astype(np.float32)
mod_np = rng.uniform(0.0, 1.0, (K, H, W)).astype(np.float32)
feat_flat = feat_np.reshape(C, HW)
ref = np.zeros((K, C, H, W), dtype=np.float32)
for k in range(K):
    y, x, mk = loc_np[k, 0], loc_np[k, 1], mod_np[k]
    y0f, x0f = np.floor(y), np.floor(x)
    y0i, x0i = y0f.astype(np.int32), x0f.astype(np.int32)
    y1i, x1i = np.clip(y0i + 1, 0, W - 1), np.clip(x0i + 1, 0, W - 1)
    idx = [y0i * W + x0i, y0i * W + x1i, y1i * W + x0i, y1i * W + x1i]
    g = [feat_flat[:, i] for i in idx]
    dx, dy = x - x0f, y - y0f
    w = [(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy]
    ref[k] = (g[0] * w[0] + g[1] * w[1] + g[2] * w[2] + g[3] * w[3]) * mk

base = OUT_DIR + "/"
feat_np.tofile(base + "p2_feat.bin")
loc_np.tofile(base + "p2_loc.bin")
mod_np.tofile(base + "p2_mod.bin")
ref.tofile(base + "p2_ref.bin")
print("v2 nodes", len(nodes), "inits", len(inits))
print("feat", feat_np.shape, feat_np.nbytes, "loc", loc_np.shape, loc_np.nbytes, "mod", mod_np.shape, mod_np.nbytes)
print("ref", ref.shape, ref.nbytes, "finite", bool(np.isfinite(ref).all()), "mean", float(ref.mean()))
