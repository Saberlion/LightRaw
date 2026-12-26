import numpy as np, onnx
from onnx import helper, numpy_helper
d = '/home/w/cann92/work/osor/'
m = onnx.load(d + 'osor_encoder_fp32.onnx')
nodes = list(m.graph.node)
inits = list(m.graph.initializer)
inits.append(numpy_helper.from_array(np.array(1.0, np.float32), 'x90_break_one'))
new_nodes = []
nbreak = 0
outmap = {}
for n in nodes:
    new_nodes.append(n)
    if n.op_type == 'InstanceNormalization':
        old = n.output[0]
        nb = old + '_x90b'
        new_nodes.append(helper.make_node('Mul', [old, 'x90_break_one'], [nb], name='x90_break_' + n.name))
        outmap[old] = nb
        nbreak += 1
# rewire consumers (all nodes incl. new break nodes must not be changed; break inputs are old output - fine)
for n in new_nodes:
    for i, inp in enumerate(list(n.input)):
        if inp in outmap and not n.name.startswith('x90_break_'):
            n.input[i] = outmap[inp]
m.graph.ClearField('node'); m.graph.node.extend(new_nodes)
m.graph.ClearField('initializer'); m.graph.initializer.extend(inits)
onnx.save(m, d + 'osor_encoder_fp32_b.onnx')
print('breaks inserted:', nbreak)
