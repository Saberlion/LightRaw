"""ORT equivalence check of the split ESAM3 decoder (original vs geometry +
fixed transformer) on seeded random inputs.

usage: esam3dec_verify.py <dir with dec_sim/geo/tf onnx>
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, numpy_helper

d = sys.argv[1]
ort.set_default_logger_severity(3)
orig = ort.InferenceSession(d + "/dec_sim.onnx", providers=["CPUExecutionProvider"])
geo = ort.InferenceSession(d + "/esam3_dec_geo.onnx", providers=["CPUExecutionProvider"])
tf = ort.InferenceSession(d + "/esam3_dec_tf.onnx", providers=["CPUExecutionProvider"])
model = onnx.load(d + "/dec_sim.onnx")
types = {i.name: i.type.tensor_type.elem_type for i in model.graph.input}
shapes = {
    i.name: [dd.dim_value for dd in i.type.tensor_type.shape.dim] for i in model.graph.input
}


def make_inputs(rng, exemplars_on, padding_some):
    feed = {}
    for name, shape in shapes.items():
        t = types[name]
        if t == TensorProto.FLOAT:
            if name == "exemplar_boxes":
                b = rng.uniform(0.05, 0.95, size=shape).astype(np.float32)
                b[..., 2:] = np.clip(b[..., :2] + rng.uniform(0.05, 0.4, size=tuple(shape[:-1]) + (2,)), 0, 1).astype(np.float32)
                feed[name] = b
            elif name == "exemplar_mask":
                feed[name] = np.full(shape, 1.0 if exemplars_on else 0.0, np.float32)
            elif name == "language_padding":
                # the text encoder emits a 0/1 mask (1 = padded position)
                pad = np.zeros(shape, np.float32)
                if padding_some:
                    pad[0, -8:] = 1.0
                feed[name] = pad
            else:
                feed[name] = (rng.standard_normal(shape) * 0.5).astype(np.float32)
        else:
            if name == "exemplar_labels":
                feed[name] = np.ones(shape, np.int64)
            elif name == "language_padding":
                pad = np.zeros(shape, np.int64)
                if padding_some:
                    pad[0, -8:] = 1
                feed[name] = pad
            else:
                feed[name] = np.ones(shape, np.int64)
    return feed


def cos(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


ok = True
for case, (ex_on, pad_some) in enumerate([(True, False), (False, True)]):
    rng = np.random.default_rng(case)
    feed = make_inputs(rng, ex_on, pad_some)
    ref = orig.run(None, feed)
    mid = geo.run(None, {k: feed[k] for k in [i.name for i in geo.get_inputs()]})
    tf_feed = {k: feed[k] for k in [i.name for i in tf.get_inputs()] if k in feed}
    tf_feed.update({o.name: v for o, v in zip(geo.get_outputs(), mid)})
    got = tf.run(None, tf_feed)
    for name, r, g in zip([o.name for o in orig.get_outputs()], ref, got):
        c = cos(r, g)
        flag = "ok" if c > 0.99999 else "DIFF"
        ok &= c > 0.99999
        print("case %d %-14s cos %.8f  ref[%.4f..%.4f] got[%.4f..%.4f] %s" % (
            case, name, c, r.min(), r.max(), g.min(), g.max(), flag))

# the four output Gathers must now read index 5
m = onnx.load(d + "/esam3_dec_tf.onnx")
consts = {n.output[0]: numpy_helper.to_array(a.t) for n in m.graph.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"}
consts.update({i.name: numpy_helper.to_array(i) for i in m.graph.initializer})
idxs = sorted({int(consts[n.input[1]].reshape(-1)[0]) for n in m.graph.node if n.op_type == "Gather" and n.input[1] in consts})
print("Gather index constants still present in the transformer:", idxs[:12], "| -1 present:", -1 in idxs)
print("EQUIVALENT" if ok else "NOT EQUIVALENT")
