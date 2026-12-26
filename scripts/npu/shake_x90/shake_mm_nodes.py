import onnx, numpy as np
from onnx import numpy_helper, shape_inference
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
inits = {i.name: i for i in m.graph.initializer}
for i in range(53, 60):
    n = m.graph.node[i]
    print(i, n.op_type, n.name.split('/')[-1], 'attrs', [(a.name, list(a.ints) if a.type==7 else a.i if a.type==2 else '') for a in n.attribute])
    for j, x in enumerate(n.input):
        if x in inits:
            a = numpy_helper.to_array(inits[x]); print('   init', j, x[:50], a.shape, a.dtype, a.reshape(-1)[:2])
        else: print('   in ', j, x[-55:], sh.get(x))
    print('   out', n.output[0][-50:], sh.get(n.output[0]))
