import numpy as np, onnx, onnxruntime as ort
from onnx.utils import extract_model
d = '/home/w/cann92/work/shake/'
m = onnx.load(d + 'shake_x90_cm.onnx')
xname = m.graph.node[53].output[0]
rname = m.graph.node[58].output[0]
mname = m.graph.node[59].output[0]
extract_model(d + 'shake_x90_cm.onnx', d + 'mm_rt.onnx', [xname], [rname], check_model=False)
extract_model(d + 'shake_x90_cm.onnx', d + 'mm_mat.onnx', [rname], [mname], check_model=False)
rng = np.random.default_rng(11)
x = (rng.standard_normal((1,288,384,384)).astype(np.float32) * 0.5)
y = ort.InferenceSession(d + 'mm_rt.onnx', providers=['CPUExecutionProvider']).run(None, {xname: x})[0]
x.tofile(d + 'mm_rt_in.bin'); y.astype(np.float32).tofile(d + 'mm_rt_ref.bin')
z = ort.InferenceSession(d + 'mm_mat.onnx', providers=['CPUExecutionProvider']).run(None, {rname: y})[0]
y.tofile(d + 'mm_mat_in.bin'); z.astype(np.float32).tofile(d + 'mm_mat_ref.bin')
print('rt', y.shape, 'mat', z.shape)
