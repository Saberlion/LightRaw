import numpy as np, onnx, onnxruntime as ort
from onnx.utils import extract_model
d = '/home/w/cann92/work/shake/'
m = onnx.load(d + 'shake_x90_cm.onnx')
iname = m.graph.node[52].output[0]
oname = m.graph.node[59].output[0]
extract_model(d + 'shake_x90_cm.onnx', d + 'mm_ctx.onnx', [iname], [oname], check_model=False)
x = np.fromfile(d + 'u_n2_ref.bin', np.float32).reshape(1,48,384,384)
x.tofile(d + 'mm_ctx_in.bin')
y = ort.InferenceSession(d + 'mm_ctx.onnx', providers=['CPUExecutionProvider']).run(None, {iname: x})[0]
y.astype(np.float32).tofile(d + 'mm_ctx_ref.bin')
print('mm_ctx', y.shape, float(y.min()), float(y.max()))
