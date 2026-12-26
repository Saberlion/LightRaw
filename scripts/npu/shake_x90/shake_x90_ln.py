import onnx, numpy as np
from onnx import numpy_helper, shape_inference
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
inits = {i.name: i for i in m.graph.initializer}
for i in range(5, 15):
    n = m.graph.node[i]
    print(i, n.op_type, n.name[-40:], 'in:', [x[:70] for x in n.input], 'out shape', sh.get(n.output[0]))
    for x in n.input:
        if x in inits:
            a = numpy_helper.to_array(inits[x]); print('      init', x[:60], a.shape, a.reshape(-1)[:3])
print('x shape', sh.get(m.graph.node[5].input[0]))
