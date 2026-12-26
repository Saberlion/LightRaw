import numpy as np, onnx, onnxruntime as ort
from onnx.utils import extract_model
d = '/home/w/cann92/work/shake/'
src = d + 'shake_x90_cm.onnx'
xname = '/patch_embed/proj/Conv_output_0'
oname = '/encoder_level1/encoder_level1.0/norm2/Add_1_output_0'
extract_model(src, d + 'shake_ln_micro.onnx', [xname], [oname], check_model=False)
m = onnx.load(d + 'shake_ln_micro.onnx')
print('micro nodes', len(m.graph.node), 'inputs', [i.name for i in m.graph.input], 'outputs', [o.name for o in m.graph.output])
x = np.random.default_rng(0).standard_normal((1,48,384,384)).astype(np.float32) * 0.5
x.tofile(d + 'shake_ln_in.bin')
y = ort.InferenceSession(d + 'shake_ln_micro.onnx', providers=['CPUExecutionProvider']).run(None, {xname: x})[0]
y.astype(np.float32).tofile(d + 'shake_ln_ref.bin')
print('ref', y.shape, float(y.min()), float(y.max()))
