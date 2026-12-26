"""Which activation ops does the X90 npucl store accept (fp16), for a GELU rewrite?
Builds Tanh / Exp / Sigmoid / Erf single-op micro graphs."""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F16 = TensorProto.FLOAT16
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for op in ["Tanh", "Exp", "Sigmoid", "Erf", "Gelu"]:
    nodes = [helper.make_node(op, ["a"], ["out"])]
    g = helper.make_graph(nodes, "act_" + op.lower(), [helper.make_tensor_value_info("a", F16, [1, 2304, 2560])],
                          [helper.make_tensor_value_info("out", F16, [1, 2304, 2560])])
    opset = 20 if op == "Gelu" else 18
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    try:
        onnx.checker.check_model(m)
    except Exception as e:
        print(op, "checker:", e)
    onnx.save(m, os.path.join(out, "act_" + op.lower() + ".onnx"))
print("wrote")
