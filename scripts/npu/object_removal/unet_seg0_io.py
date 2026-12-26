"""Prepare seg0 device inputs in OMG's input order and an ORT reference output.

OMG orders model inputs by topological first use (the ONNX graph.input list
order is not what the runtime exposes).  This script derives the first-use
order from the node list, writes the four input blobs named seg0_in<k>.bin in
that order, runs the same segment with onnxruntime CPU as the reference and
writes seg0_ref<k>.f32 (order = ONNX graph.output order) plus a small
seg0_meta.json listing names / shapes in both orders.
"""
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

d = "/home/w/cann92/work/osor/useg"
rw = "/home/w/cann92/work/osor/rwcheck"
seg = os.path.join(d, "unet_seg0.onnx")

m = onnx.load(seg)
g = m.graph
g_inputs = [i for i in g.input]
gi_names = [i.name for i in g_inputs]
order = []
for n in g.node:
    for x in n.input:
        if x in gi_names and x not in order:
            order.append(x)
print("declared graph.input order:", gi_names)
print("topological first-use order:", order)
print("declared names / dims:", [(i.name, [dd.dim_value for dd in i.type.tensor_type.shape.dim]) for i in g_inputs])

files = {"input": os.path.join(rw, "check_in.f32"), "pe": os.path.join(rw, "pe.f16"),
         "_to_copy_1": os.path.join(rw, "_to_copy_1.f16"), "_to_copy_3": os.path.join(rw, "_to_copy_3.f16")}
for k, nm in enumerate(order):
    arr = np.fromfile(files[nm], np.uint8)
    arr.tofile(os.path.join(d, f"seg0_in{k}.bin"))
    print(f"  seg0_in{k}.bin <- {nm} ({arr.size} bytes)")

# ORT reference run
so = ort.SessionOptions()
so.intra_op_num_threads = 8
sess = ort.InferenceSession(seg, so, providers=["CPUExecutionProvider"])
feeds = {}
for i in sess.get_inputs():
    feeds[i.name] = np.fromfile(files[i.name], np.float32 if i.name == "input" else np.float16).reshape(i.shape)
outs = sess.run(None, feeds)
out_names = [o.name for o in sess.get_outputs()]
print("outputs:", [(o.name, list(o.shape), str(o.type)) for o in sess.get_outputs()])
for k, o in enumerate(outs):
    o.astype(np.float32).tofile(os.path.join(d, f"seg0_ref{k}.f32"))
meta = {"input_order": order, "output_names": out_names, "out_shapes": [list(o.shape) for o in outs],
        "out_dtypes": [str(o.dtype) for o in outs]}
json.dump(meta, open(os.path.join(d, "seg0_meta.json"), "w"), indent=1)
print("wrote seg0_ref*.f32 and seg0_meta.json")
