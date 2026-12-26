"""OSOR-SDXL encoder/decoder: the ONNX files are fp16 (Cast f32->f16 at the input,
fp16 weights, Cast f16->f32 at the output). X90's OMG fails on the fp16 graph
(InstnaceNormMulAddFusion CalcWeigtSize failed). Convert weights to float32 and
make the input Cast a no-op (float32), so the graph is plain fp32.

usage: osor_fp32.py <in.onnx> <out.onnx>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
converted = 0
for i, init in enumerate(m.graph.initializer):
    if init.data_type == TensorProto.FLOAT16:
        arr = numpy_helper.to_array(init).astype(np.float32)
        m.graph.initializer[i].CopyFrom(numpy_helper.from_array(arr, init.name))
        converted += 1
cast_fixed = 0
for n in m.graph.node:
    if n.op_type == "Cast":
        for a in n.attribute:
            if a.name == "to" and a.i == 10:
                a.i = 1  # fp16 -> fp32
                cast_fixed += 1
    if n.op_type == "Constant":
        for a in n.attribute:
            if a.name == "value" and a.t.data_type == TensorProto.FLOAT16:
                a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32), a.t.name or "c"))
print("converted inits:", converted, "casts fixed:", cast_fixed)
onnx.save(m, dst)
