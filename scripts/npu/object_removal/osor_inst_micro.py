import numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto
d = '/home/w/cann92/work/osor/'
m = onnx.load(d + 'osor_encoder_fp32.onnx')
inst = [n for n in m.graph.node if n.op_type == 'InstanceNormalization'][0]
print('inst', inst.name, list(inst.input), list(inst.output), [(a.name, list(numpy_helper.to_array(next(i for i in m.graph.initializer if i.name == x)).shape) if x in [i.name for i in m.graph.initializer] else None) for a in [] for x in inst.input])
inits = {i.name: i for i in m.graph.initializer}
sc = numpy_helper.to_array(inits[inst.input[1]]); bi = numpy_helper.to_array(inits[inst.input[2]])
print('scale', sc.shape, sc.dtype, 'bias', bi.shape)
g = helper.make_graph([helper.make_node('InstanceNormalization', ['x', 's', 'b'], ['y'], epsilon=1e-5)],
    'inst_micro', [helper.make_tensor_value_info('x', 1, [1,32,2359296])],
    [helper.make_tensor_value_info('y', 1, [1,32,2359296])],
    initializer=[numpy_helper.from_array(sc.astype(np.float32), 's'), numpy_helper.from_array(bi.astype(np.float32), 'b')])
onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid('', 18)]), d + 'inst_micro.onnx')
x = np.random.default_rng(0).standard_normal((1,32,2359296)).astype(np.float32)
x.tofile('/mnt/c/workspace/LightRaw/tmp-npu/osor/inst_in.bin')
import onnxruntime as ort
y = ort.InferenceSession(d + 'inst_micro.onnx', providers=['CPUExecutionProvider']).run(None, {'x': x})[0]
y.tofile('/mnt/c/workspace/LightRaw/tmp-npu/osor/inst_ref.bin')
print('micro built; ort y stats', float(y.min()), float(y.max()))
