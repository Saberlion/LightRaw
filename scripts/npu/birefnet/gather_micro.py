"""Gather micro tests for BiRefNet's deformable sampling on XE90.

The sampling gathers N = H*W rows (up to 3,211,264 at 1024x1024) from a
[H*W, C] feature table with int32 indices. Earlier notes report a restore
failure for the gathered segment and a run failure (0x56060020) above
2,097,152 indices. These models re-measure both with clean names.

usage: gather_micro.py <out_dir> <golden_dir>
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
rng = np.random.default_rng(0)
ort.set_default_logger_severity(3)
ROWS, C = 68644, 64
data = rng.normal(0, 1, (ROWS, C)).astype(np.float32)


def run(name, nodes, feeds, inits):
    inputs = [helper.make_tensor_value_info(k, TensorProto.INT32 if k.startswith("idx") else TensorProto.FLOAT, list(v.shape)) for k, v in feeds.items()]
    out = onnx.ValueInfoProto()
    out.name = "y"
    out.type.tensor_type.elem_type = TensorProto.FLOAT
    model = helper.make_model(helper.make_graph(nodes, name, inputs, [out], initializer=inits), opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, os.path.join(out_dir, name + ".onnx"))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    o = sess.run(None, feeds)[0]
    for k, (key, v) in enumerate(feeds.items()):
        np.ascontiguousarray(v).tofile(os.path.join(golden_dir, "%s.in%d.bin" % (name, k)))
    o.astype(np.float32).tofile(os.path.join(golden_dir, "%s.gold0.bin" % name))
    print(name, "indices", o.shape[0], "->", o.shape)


for n in (1_000_000, 1_605_632, 2_097_152, 2_400_000, 3_211_264):
    idx = rng.integers(0, ROWS, n).astype(np.int32)
    if n <= 2_097_152:
        run("g_%d" % n, [helper.make_node("Gather", ["data", "idx"], ["y"], axis=0)], {"idx": idx},
            [numpy_helper.from_array(data, "data")])
    else:  # two gathers of at most half each, fed as two int32 inputs, then concatenated
        half = (n + 1) // 2
        run("g_split_%d" % n,
            [helper.make_node("Gather", ["data", "idx0"], ["y0"], axis=0), helper.make_node("Gather", ["data", "idx1"], ["y1"], axis=0),
             helper.make_node("Concat", ["y0", "y1"], ["y"], axis=0)],
            {"idx0": idx[:half], "idx1": idx[half:]},
            [numpy_helper.from_array(data, "data")])
