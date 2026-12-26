import numpy as np, onnx
from onnx import helper, numpy_helper
d = '/home/w/cann92/work/osor/'
m = onnx.load(d + 'osor_encoder_fp32.onnx')
nodes = list(m.graph.node)
n3 = nodes[3]
assert n3.op_type == 'InstanceNormalization'
x = n3.input[0]; out = n3.output[0]
eps = 1e-6
inits = list(m.graph.initializer)
inits += [numpy_helper.from_array(np.array([2], np.int64), 'x90rm_axes'),
          numpy_helper.from_array(np.array(eps, np.float32), 'x90rm_eps'),
          numpy_helper.from_array(np.array(1.0, np.float32), 'x90rm_one')]
rep = [
    helper.make_node('ReduceMean', [x, 'x90rm_axes'], ['x90rm_mean'], name='x90rm_mean_n', keepdims=1),
    helper.make_node('Sub', [x, 'x90rm_mean'], ['x90rm_sub'], name='x90rm_sub_n'),
    helper.make_node('Mul', ['x90rm_sub', 'x90rm_sub'], ['x90rm_sq'], name='x90rm_sq_n'),
    helper.make_node('ReduceMean', ['x90rm_sq', 'x90rm_axes'], ['x90rm_var'], name='x90rm_var_n', keepdims=1),
    helper.make_node('Add', ['x90rm_var', 'x90rm_eps'], ['x90rm_add'], name='x90rm_add_n'),
    helper.make_node('Sqrt', ['x90rm_add'], ['x90rm_sqrt'], name='x90rm_sqrt_n'),
    helper.make_node('Div', ['x90rm_one', 'x90rm_sqrt'], ['x90rm_div'], name='x90rm_div_n'),
    helper.make_node('Mul', ['x90rm_sub', 'x90rm_div'], [out], name='x90rm_norm_n'),
]
nodes2 = nodes[:3] + rep + nodes[4:]
m.graph.ClearField('node'); m.graph.node.extend(nodes2)
m.graph.ClearField('initializer'); m.graph.initializer.extend(inits)
m.graph.ClearField('output')
m.graph.output.append(helper.make_tensor_value_info('group_norm', 1, [1, 128, 768, 768]))
onnx.save(m, d + 'enc_r006b.onnx')
print('written r006b, nodes', len(nodes2))
