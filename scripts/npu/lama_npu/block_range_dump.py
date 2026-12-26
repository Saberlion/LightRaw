"""Print every node of one encoder block with the value range of its output (ORT fp32).

usage: block_range_dump.py <model.onnx> <nat input.bin> <nat mask.bin> [first [last]]"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto

model_path, image_bin, mask_bin = sys.argv[1:4]
m = onnx.load(model_path)
nodes = list(m.graph.node)
names = [n.name for n in nodes]
i0 = int(sys.argv[4]) if len(sys.argv) > 4 else names.index("node_add_18482")
i1 = int(sys.argv[5]) if len(sys.argv) > 5 else names.index("node_add_19253")
sub = nodes[i0:i1 + 1]
outs = [o for n in sub for o in n.output if o]
new = onnx.ModelProto()
new.CopyFrom(m)
for o in outs:
    new.graph.output.append(helper.make_tensor_value_info(o, TensorProto.FLOAT, None))
ort.set_default_logger_severity(3)
sess = ort.InferenceSession(new.SerializeToString(), providers=["CPUExecutionProvider"])
feeds = {}
for i in sess.get_inputs():
    if i.name in ("image", "input", "images"):
        feeds[i.name] = np.fromfile(image_bin, np.float32).reshape(1, 3, 768, 768)
    elif "mask" in i.name:
        feeds[i.name] = np.fromfile(mask_bin, np.float32).reshape(1, 1, 768, 768)
    else:
        feeds[i.name] = np.fromfile(image_bin, np.float32).reshape([d if isinstance(d, int) else 1 for d in i.shape])
res = sess.run(outs, feeds)
vals = {}
for o, v in zip(outs, res):
    vals[o] = v.astype(np.float32)
for n in sub:
    o = n.output[0]
    if o not in vals:
        continue
    v = vals[o]
    print("%-26s %-18s min %10.3f max %10.3f rms %9.3f  <- %s" % (n.name[:26], n.op_type, float(v.min()), float(v.max()), float(np.sqrt((v.astype(np.float64) ** 2).mean())), ",".join(x[-22:] for x in n.input[:3])))
