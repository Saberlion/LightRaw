import numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto
d = '/home/w/cann92/work/shake/'
# erf micro
g = helper.make_graph([helper.make_node('Erf', ['x'], ['y'])], 'erf_micro',
    [helper.make_tensor_value_info('x', 1, [1,16,64,64])], [helper.make_tensor_value_info('y', 1, [1,16,64,64])])
onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)]), d + 'erf_micro.onnx')
# gain transpose micro
rng = np.random.default_rng(0)
w = rng.standard_normal((288, 2304, 80)).astype(np.float32) * 0.1
g3 = rng.standard_normal((1, 288, 80)).astype(np.float32)
g = helper.make_graph([
    helper.make_node('Transpose', ['x'], ['ta'], perm=[1,0,2]),
    helper.make_node('Mul', ['ta', 'g3'], ['tm']),
    helper.make_node('Transpose', ['tm'], ['y'], perm=[1,0,2]),
], 'gain_micro', [helper.make_tensor_value_info('x', 1, [288,2304,80])], [helper.make_tensor_value_info('y', 1, [288,2304,80])],
   initializer=[numpy_helper.from_array(g3, 'g3')])
onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)]), d + 'gain_micro.onnx')
print('micros written')
