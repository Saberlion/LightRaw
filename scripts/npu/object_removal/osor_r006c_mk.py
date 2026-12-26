import numpy as np, onnx
from onnx import helper, numpy_helper
d = '/home/w/cann92/work/osor/'
m = onnx.load(d + 'osor_encoder_fp32.onnx')
nodes = list(m.graph.node)
# change consumer of val_12 (node 4 Reshape) to read val_12_x90m
for n in nodes[4:]:
    for i, inp in enumerate(list(n.input)):
        if inp == 'val_12':
            n.input[i] = 'val_12_x90m'
ins = helper.make_node('Mul', ['val_12', 'x90_one_scalar'], ['val_12_x90m'], name='x90_break_mul')
nodes2 = nodes[:4] + [ins] + nodes[4:]
inits = list(m.graph.initializer) + [numpy_helper.from_array(np.array(1.0, np.float32), 'x90_one_scalar')]
m.graph.ClearField('node'); m.graph.node.extend(nodes2)
m.graph.ClearField('initializer'); m.graph.initializer.extend(inits)
m.graph.ClearField('output')
m.graph.output.append(helper.make_tensor_value_info('group_norm', 1, [1, 128, 768, 768]))
onnx.save(m, d + 'enc_r006c.onnx')
print('written r006c correctly')
