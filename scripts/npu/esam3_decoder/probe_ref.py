"""ORT references + device comparison for intermediate-tensor probes.

  probe_ref.py <dir> <nodes-file>            # write fix/ref_<tensor>.bin for each node
  probe_ref.py <dir> <nodes-file> <devdir>   # ... and compare <devdir>/probe.<i>.bin with them

The node names come from omg_probe.sh's <out>.nodes file (one node per line,
in the --out_nodes order); the reference tensor is the node's output 0.
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

d, nodes_file = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else None
ort.set_default_logger_severity(3)
fix = os.path.join(d, "fix")
nodes = [ln.strip() for ln in open(nodes_file, encoding="utf-8") if ln.strip()]
geo = ort.InferenceSession(d + "/esam3_dec_geo_sim.onnx" if os.path.exists(d + "/esam3_dec_geo_sim.onnx") else d + "/esam3_dec_geo.onnx", providers=["CPUExecutionProvider"])
tf = onnx.load(d + "/esam3_dec_tf_npu.onnx")
by_name = {n.name: n for n in tf.graph.node}
outs = []
for name in nodes:
    tensor = by_name[name].output[0]
    outs.append((name, tensor))
    if not any(o.name == tensor for o in tf.graph.output):
        tf.graph.output.append(onnx.helper.make_tensor_value_info(tensor, onnx.TensorProto.FLOAT, None))
s = ort.InferenceSession(tf.SerializeToString(), providers=["CPUExecutionProvider"])
orig = onnx.load(d + "/dec_sim.onnx")
feed = {}
for i in orig.graph.input:
    arr = np.fromfile(os.path.join(fix, i.name.strip("/") + ".bin"), dtype=np.int64 if i.type.tensor_type.elem_type == onnx.TensorProto.INT64 else np.float32)
    feed[i.name] = arr.reshape([x.dim_value for x in i.type.tensor_type.shape.dim])
mid = geo.run(None, {k: feed[k] for k in [i.name for i in geo.get_inputs()]})
tf_feed = {k: feed[k] for k in [i.name for i in s.get_inputs()] if k in feed}
tf_feed.update({o.name: v for o, v in zip(geo.get_outputs(), mid)})
got = dict(zip([o.name for o in s.get_outputs()], s.run(None, tf_feed)))


def safe(n):
    return n.strip("/").replace("/", "_")


for i, (name, tensor) in enumerate(outs):
    ref = np.ascontiguousarray(got[tensor]).astype(np.float32)
    if ref.dtype == np.bool_:
        ref = ref.astype(np.float32)
    ref.tofile(os.path.join(fix, "ref_%d_%s.bin" % (i, safe(tensor))))
    line = "probe[%d] %-58s shape %-18s ref[min %.4f max %.4f]" % (i, name[-58:], list(ref.shape), ref.min(), ref.max())
    if dev:
        path = os.path.join(dev, "probe.%d.bin" % i)
        if os.path.exists(path):
            dv = np.fromfile(path, np.float32, count=ref.size)
            if dv.size == ref.size:
                # masked attention scores contain -inf: compare the finite
                # entries only and report how the non-finite ones were produced
                fin = np.isfinite(ref.reshape(-1)) & np.isfinite(dv)
                a, b = ref.reshape(-1)[fin].astype(np.float64), dv.astype(np.float64)[fin]
                cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
                bad = int((~np.isfinite(ref.reshape(-1))).sum())
                devbad = int((~np.isfinite(dv)).sum())
                line += " | DEVICE cos %.6f maxdiff %.4f (non-finite ref %d, device %d; finite min dev %.4f)" % (
                    cos, float(np.abs(a - b).max()), bad, devbad, dv[np.isfinite(dv)].min() if np.isfinite(dv).any() else float("nan"))
            else:
                line += " | (size mismatch %d)" % dv.size
        else:
            line += " | (no device output)"
    print(line)
