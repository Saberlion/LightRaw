import numpy as np, onnx, onnxruntime as ort
from onnx.utils import extract_model
d = '/home/w/cann92/work/shake/'
m = onnx.load(d + 'shake_x90_cm.onnx')
x = np.fromfile(d + 'fix/input.bin', np.float32).reshape(1,3,384,384)
for idx, tag in ((52,'u_n2'), (53,'u_pi'), (59,'u_mm1'), (63,'u_mm2'), (70,'u_dw'), (75,'u_ffn'), (79,'u_po')):
    oname = m.graph.node[idx].output[0]
    extract_model(d + 'shake_x90_cm.onnx', d + tag + '.onnx', ['input'], [oname], check_model=False)
    y = ort.InferenceSession(d + tag + '.onnx', providers=['CPUExecutionProvider']).run(None, {'input': x})[0]
    y.astype(np.float32).tofile(d + tag + '_ref.bin')
    print(tag, idx, y.shape, 'min %.2f max %.2f' % (float(y.min()), float(y.max())))
