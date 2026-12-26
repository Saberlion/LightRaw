import onnx, numpy as np
from onnx import numpy_helper
m = onnx.load('/home/w/cann92/work/shake/shake_fix_sim.onnx')
inits = {i.name: i for i in m.graph.initializer}
by = {n.name: n for n in m.graph.node}
pre = '/decoder_level1/decoder_level1.0/norm1/'
for suf in ('Add', 'Div', 'Mul_3', 'Add_1', 'Mul_2'):
    n = by[pre + suf]
    print(n.name, n.op_type, list(n.input))
    for i in n.input:
        if i in inits:
            a = numpy_helper.to_array(inits[i]); print('   init', i, a.shape, a.dtype, a.reshape(-1)[:3])
        else:
            print('   dyn', i)
