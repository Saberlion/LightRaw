"""Simulate fp16 intermediate storage in ORT: after every node, round its outputs
to fp16 and back to fp32. Compare with the NPU output to see whether the NPU
error is plain fp16 rounding or something more.

usage: fp16_sim.py <model.onnx> <input.bin> <mask.bin> <out.bin>"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto

model_path, image_bin, mask_bin, out_bin = sys.argv[1:5]
m = onnx.load(model_path)
g = m.graph
rename = {}
new_nodes = []
for n in g.node:
    inputs = [rename.get(i, i) for i in n.input]
    h_outs = [o + "__h" if o else o for o in n.output]
    attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
    new_nodes.append(helper.make_node(n.op_type, inputs, h_outs, name=n.name, **attrs))
    for o in n.output:
        if o:
            new_nodes.append(helper.make_node("Cast", [o + "__h"], [o + "__f"], to=TensorProto.FLOAT16, name=o + "__c"))
            new_nodes.append(helper.make_node("Cast", [o + "__f"], [o + "__r"], to=TensorProto.FLOAT, name=o + "__d"))
            rename[o] = o + "__r"
for o in g.output:
    o.name = rename.get(o.name, o.name)
onnx.save(helper.make_model(helper.make_graph(new_nodes, g.name, list(g.input), list(g.output), initializer=list(g.initializer)),
                            opset_imports=list(m.opset_import)), model_path + ".f16.onnx")

ort.set_default_logger_severity(3)
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(model_path + ".f16.onnx", so, providers=["CPUExecutionProvider"])
feeds = {}
for i in sess.get_inputs():
    feeds[i.name] = np.fromfile(mask_bin if "mask" in i.name else image_bin, np.float32).reshape(1, (1 if "mask" in i.name else 3), 768, 768)
y = sess.run(None, feeds)[0]
y.astype(np.float32).tofile(out_bin)
print("fp16-sim output", y.shape, "range", float(y.min()), float(y.max()))
