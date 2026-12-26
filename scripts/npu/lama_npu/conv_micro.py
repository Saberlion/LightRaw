"""Build single-op micro tests for the high-gain convolutions of one LaMa block.

usage: conv_micro.py <model.onnx> <dump-dir> <out-dir> <node-name> [<node-name> ...]
Expects <dump-dir>/<producer-node-name>.bin + .shape for each conv's activation input.
"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

model_path, dump, out = sys.argv[1:4]
names = sys.argv[4:]
os.makedirs(out, exist_ok=True)
m = onnx.load(model_path)
by = {n.name: n for n in m.graph.node}
inits = {i.name: i for i in m.graph.initializer}
producer = {o: n for n in m.graph.node for o in n.output}
for nm in names:
    n = by[nm]
    xname = n.input[0]
    pnode = producer[xname]
    x = np.fromfile(os.path.join(dump, pnode.name + ".bin"), np.float32)
    shape = [int(v) for v in open(os.path.join(dump, pnode.name + ".shape")).read().split()]
    x = x.reshape(shape)
    nn = onnx.NodeProto()
    nn.CopyFrom(n)
    nn.input[0] = "x"
    nn.output[0] = "y"
    extra = [inits[i] for i in n.input[1:] if i in inits]
    g = helper.make_graph([nn], nm, [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], initializer=extra)
    onnx.save(helper.make_model(g, opset_imports=list(m.opset_import)), os.path.join(out, "t_" + nm + ".onnx"))
    x.tofile(os.path.join(out, "t_" + nm + ".in0.bin"))
    print(nm, "from", pnode.name, shape, "weights", [(i.name.split(".")[-2:], list(i.dims)) for i in extra])
