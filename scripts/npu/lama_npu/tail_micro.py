"""Micro tests for the LaMa decoder tail with the exact natural-image tensors.

Builds single-op models (input = a dumped tensor, weights from the model) and a
sub-model for the whole tail, to find where the NPU's fp16 output starts to
deviate from the fp32 reference.

usage: tail_micro.py <model.onnx> <dump-dir> <out-dir>"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

model_path, dump, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
m = onnx.load(model_path)
inits = {i.name: i for i in m.graph.initializer}


def make(name, node, in_tensor, out_tensor, extra_inits=()):
    x = np.fromfile(os.path.join(dump, in_tensor + ".bin"), np.float32)
    # shape is recorded in a side file <tensor>.shape
    shape = [int(v) for v in open(os.path.join(dump, in_tensor + ".shape")).read().split()]
    n = onnx.NodeProto()
    n.CopyFrom(node)
    n.input[0] = "x"
    n.output[0] = "y"
    graph = helper.make_graph(
        [n], name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        initializer=list(extra_inits))
    mm = helper.make_model(graph, opset_imports=list(m.opset_import))
    onnx.save(mm, os.path.join(out, name + ".onnx"))
    x.tofile(os.path.join(out, name + ".in0.bin"))
    print(name, "from", in_tensor, shape)


by = {n.name: n for n in m.graph.node}
for node_name, input_tensor, tag in (
        ("node_conv2d_221", "node_pad_114", "conv7"),
        ("node_ConvTranspose_10713", "node_cat_73", "ct13"),
        ("node_ConvTranspose_10714", "node_relu_149", "ct14"),
        ("node_ConvTranspose_10715", "node_relu_150", "ct15"),
        ("node_sigmoid", "node_conv2d_221", "sig")):
    n = by[node_name]
    w = [inits[i] for i in n.input[1:]]
    make("t_" + tag, n, input_tensor, None, w)

print('done')
