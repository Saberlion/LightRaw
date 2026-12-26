"""Micro tests for one FFC block (block 138) on XE90:
  b138   : whole FFC branch (relu_97 -> add_18482) from the actual natural-image input
  mm_a   : flat1 @ MA (the built transform's Part-2 matmul, K=192)
  conv1  : the 1x1 Conv 384->384 + Relu of the same block
  e_mat  : flat2 @ ME

usage: ffc_block_micro.py <model.onnx> <dump-dir> <out-dir>"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

model_path, dump, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
m = onnx.load(model_path)
inits = {i.name: i for i in m.graph.initializer}
by = {n.name: n for n in m.graph.node}


def load(name):
    x = np.fromfile(os.path.join(dump, name + ".bin"), np.float32)
    shape = [int(v) for v in open(os.path.join(dump, name + ".shape")).read().split()]
    return x.reshape(shape)


def save(name, nodes, feeds, init_names):
    inputs = [helper.make_tensor_value_info(k, onnx.TensorProto.FLOAT, list(v.shape)) for k, v in feeds.items()]
    copies = [numpy_helper.from_array(numpy_helper.to_array(inits[i]), "w%d" % k) for k, i in enumerate(init_names)]
    graph = helper.make_graph(nodes, name, inputs, [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
                              initializer=copies)
    mm = helper.make_model(graph, opset_imports=list(m.opset_import))
    onnx.save(mm, os.path.join(out, name + ".onnx"))
    for k, (key, v) in enumerate(feeds.items()):
        np.ascontiguousarray(v, np.float32).tofile(os.path.join(out, "%s.in%d.bin" % (name, k)))
    print(name, "nodes", len(nodes), {k: list(v.shape) for k, v in feeds.items()})


# whole FFC branch + residual add
onnx.utils.extract_model(model_path, os.path.join(out, "b138.onnx"), ["relu_97"], ["add_18482"], check_model=False)
bm = onnx.load(os.path.join(out, "b138.onnx"))
old = bm.graph.input[0].name
bm.graph.input[0].name = "x"
for n in bm.graph.node:
    for k, i in enumerate(n.input):
        if i == old:
            n.input[k] = "x"
onnx.save(bm, os.path.join(out, "b138.onnx"))
x = load("node_relu_97")
x.tofile(os.path.join(out, "b138.in0.bin"))
print("b138: nodes", len(bm.graph.node), "input", x.shape)

# matmul a: flat1 @ k_MA
flat1 = load("ffc_node_matmul_138_flat1")
wa = "ffc_node_matmul_138_k_MA"
save("mm_a", [helper.make_node("MatMul", ["x", "w0"], ["y"])], {"x": flat1}, [wa])
wb = "ffc_node_matmul_138_k_MB"
save("mm_b", [helper.make_node("MatMul", ["x", "w0"], ["y"])], {"x": flat1}, [wb])

# 1x1 conv + relu
catc = load("ffc_node_matmul_138_catc")
conv = by["ffc_node_matmul_138_conv"]
save("conv1", [helper.make_node("Conv", ["x", "w0", "w1"], ["c"], name="conv"), helper.make_node("Relu", ["c"], ["y"], name="relu")],
     {"x": catc}, [conv.input[1], conv.input[2]])

# Part-4 matmul e: flat2 @ k_ME
flat2 = load("ffc_node_matmul_138_flat2")
save("mm_e", [helper.make_node("MatMul", ["x", "w0"], ["y"])], {"x": flat2}, ["ffc_node_matmul_138_k_ME"])

# Part-6 matmul: cat6 @ k_M6
cat6 = load("ffc_node_matmul_138_cat6")
save("mm_y", [helper.make_node("MatMul", ["x", "w0"], ["y"])], {"x": cat6}, ["ffc_node_matmul_138_k_M6"])
