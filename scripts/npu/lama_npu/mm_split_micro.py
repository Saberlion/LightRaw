"""Test whether splitting a MatMul's K dimension reduces the XE90 accumulation error.

Takes the mm_a / mm_e micro inputs from the tailmicro2 directory and builds
split variants: y = sum_j x[:, K_j] @ W[K_j, :].

usage: mm_split_micro.py <tailmicro2 dir> <out dir>"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)


def load_onnx(name):
    return onnx.load(os.path.join(src, name + ".onnx"))


def add_init(i):
    return numpy_helper.from_array(numpy_helper.to_array(i), i.name)


for name in ("mm_a", "mm_e", "mm_y"):
    m = load_onnx(name)
    x_name = m.graph.input[0].name
    x_shape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    w = m.graph.initializer[0]
    w_arr = numpy_helper.to_array(w)
    x = np.fromfile(os.path.join(src, name + ".in0.bin"), np.float32)
    print(name, "x", x_shape, "w", w_arr.shape)
    # matmul with x rank R: K = last axis
    K = x_shape[-1]
    if len(x_shape) == 2:
        K = x_shape[1]
    for chunks in (2, 4, 8):
        if K % chunks:
            continue
        nodes, inits = [], []
        step = K // chunks
        for j in range(chunks):
            s0 = helper.make_tensor("s%d" % j, TensorProto.INT64, [1], [j * step])
            e0 = helper.make_tensor("e%d" % j, TensorProto.INT64, [1], [(j + 1) * step])
            ax = helper.make_tensor("ax%d" % j, TensorProto.INT64, [1], [len(x_shape) - 1])
            inits += [s0, e0, ax]
            nodes.append(helper.make_node("Slice", [x_name, "s%d" % j, "e%d" % j, "ax%d" % j], ["xs%d" % j]))
            wj = numpy_helper.from_array(np.ascontiguousarray(w_arr[j * step:(j + 1) * step]), "wj%d" % j)
            inits.append(wj)
            nodes.append(helper.make_node("MatMul", ["xs%d" % j, "wj%d" % j], ["p%d" % j]))
        acc = "p0"
        for j in range(1, chunks):
            nodes.append(helper.make_node("Add", [acc, "p%d" % j], ["a%d" % j]))
            acc = "a%d" % j
        nodes.append(helper.make_node("Identity", [acc], ["y"]))
        graph = helper.make_graph(nodes, "%s_c%d" % (name, chunks), [m.graph.input[0]], [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], initializer=inits)
        mm = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        onnx.save(mm, os.path.join(out, "%s_c%d.onnx" % (name, chunks)))
        np.ascontiguousarray(x).tofile(os.path.join(out, "%s_c%d.in0.bin" % (name, chunks)))
print("written")
