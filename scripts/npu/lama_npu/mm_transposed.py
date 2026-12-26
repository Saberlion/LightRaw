"""Test whether the accuracy gain comes from the transposed matmul itself or from
the surrounding transposes: build `yT = WT @ xT` with pre-transposed inputs.

usage: mm_transposed.py <tailmicro2 dir> <out dir>"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
for name in ("mm_a", "mm_b", "mm_e", "mm_y"):
    m = onnx.load(os.path.join(src, name + ".onnx"))
    W = numpy_helper.to_array(m.graph.initializer[0])  # [K,N]
    x = np.fromfile(os.path.join(src, name + ".in0.bin"), np.float32).reshape(-1)
    shape = [int(v) for v in open(os.path.join(src, name + ".shape")).read().split()] if os.path.exists(os.path.join(src, name + ".shape")) else None
    # derive x shape from the model input
    xi = m.graph.input[0]
    xshape = [d.dim_value for d in xi.type.tensor_type.shape.dim]
    x = x.reshape(xshape)
    x2 = x.reshape(-1, W.shape[0])   # flatten all but the contracted axis
    xT = x2.T                        # [K, M]
    g = helper.make_graph([helper.make_node("MatMul", ["wT", "xT"], ["yT"])], name + "_T",
                          [helper.make_tensor_value_info("xT", TensorProto.FLOAT, list(xT.shape))],
                          [helper.make_tensor_value_info("yT", TensorProto.FLOAT, None)],
                          initializer=[numpy_helper.from_array(np.ascontiguousarray(W.T), "wT")])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), os.path.join(out, name + "_Tplain.onnx"))
    np.ascontiguousarray(xT, np.float32).tofile(os.path.join(out, name + "_Tplain.in0.bin"))
    print(name, xshape, "->", list(xT.shape), "x", W.T.shape)
