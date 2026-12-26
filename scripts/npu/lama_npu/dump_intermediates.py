"""Dump intermediate tensors of a model with a fixed input (for building micro tests).
usage: dump_intermediates.py <model.onnx> <input.bin> <mask.bin> <outdir> <node-name> [<node-name> ...]"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto

model_path, image_bin, mask_bin, outdir = sys.argv[1:5]
names = sys.argv[5:]
m = onnx.load(model_path)
by = {n.name: n for n in m.graph.node}
outs = []
for name in names:
    n = by[name]
    outs.append(n.output[0])
    m.graph.output.append(helper.make_tensor_value_info(n.output[0], TensorProto.FLOAT, None))
ort.set_default_logger_severity(3)
sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
feeds = {}
for i in sess.get_inputs():
    feeds[i.name] = np.fromfile(mask_bin if "mask" in i.name else image_bin, np.float32).reshape([d if isinstance(d, int) else 1 for d in i.shape])
res = sess.run(outs, feeds)
for name, val in zip(names, res):
    val.astype(np.float32).tofile("%s/%s.bin" % (outdir, name.replace("/", "_")))
    open("%s/%s.shape" % (outdir, name.replace("/", "_")), "w").write(" ".join(str(d) for d in val.shape))
    print("%-30s shape %-18s range [%.4g, %.4g] mean %.4g" % (name, val.shape, val.min(), val.max(), val.mean()))
