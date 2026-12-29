"""DA3 preprocessing step 3: run ONNX Runtime with every node output exposed as
a graph output to obtain concrete shapes, then write them back as value_info."""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
# types known from shape inference / value_info
try:
    inf = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
    known = {v.name: v for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
except Exception as e:  # noqa: BLE001
    print("shape inference failed:", e)
    known = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}

outs = []
for n in g.node:
    for o in n.output:
        if o and o not in known:
            known[o] = helper.make_tensor_value_info(o, TensorProto.FLOAT, None)
        outs.append(o)
# dedupe while keeping order
seen, out_names = set(), []
for o in outs:
    if o not in seen:
        seen.add(o)
        out_names.append(o)
print("node outputs:", len(out_names), "unknown type assumed float:", sum(1 for o in out_names if o not in {v.name for v in list(g.value_info) + list(g.input) + list(g.output)}))
# build a probe model with every output
probe = onnx.ModelProto()
probe.CopyFrom(m)
del probe.graph.output[:]
for o in out_names:
    v = onnx.ValueInfoProto()
    v.CopyFrom(known[o])
    if not v.type.HasField("tensor_type") or v.type.tensor_type.elem_type == 0:
        v = helper.make_tensor_value_info(o, TensorProto.FLOAT, None)
    probe.graph.output.append(v)
probe.ir_version = m.ir_version
onnx.save(probe, dst + ".probe.onnx")
ort.set_default_logger_severity(3)
try:
    sess = ort.InferenceSession(dst + ".probe.onnx", providers=["CPUExecutionProvider"])
except Exception as e:  # noqa: BLE001
    print("probe session failed:", str(e)[:500])
    raise
inp = sess.get_inputs()[0]
x = np.zeros([d if isinstance(d, int) else 1 for d in inp.shape], np.float32)
res = sess.run(None, {inp.name: x})
res_shapes = {o.name: list(r.shape) for o, r in zip(sess.get_outputs(), res)}
print("ran probe, outputs:", len(res_shapes), "sample:", list(res_shapes.items())[:3])
# write back all shapes
del g.value_info[:]
for o in out_names:
    if o in {v.name for v in g.input} or o in {v.name for v in g.output}:
        continue
    g.value_info.append(helper.make_tensor_value_info(o, TensorProto.FLOAT, res_shapes[o]))
onnx.save(m, dst)
print("wrote", dst, "value_info", len(g.value_info))
