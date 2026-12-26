import numpy as np, onnx, onnxruntime as ort
from onnx.utils import extract_model
d = '/home/w/cann92/work/shake/'
x = np.fromfile(d + 'fix/input.bin', np.float32).reshape(1,3,384,384)
for i in (1,2,3,4):
    oname = '/encoder_level1/encoder_level1.%d/Add_output_0' % i
    tag = 'tk_b%d' % i
    extract_model(d + 'shake_x90_cm.onnx', d + tag + '.onnx', ['input'], [oname], check_model=False)
    y = ort.InferenceSession(d + tag + '.onnx', providers=['CPUExecutionProvider']).run(None, {'input': x})[0]
    y.astype(np.float32).tofile(d + tag + '_ref.bin')
    print(tag, y.shape, 'min %.2f max %.2f' % (float(y.min()), float(y.max())))
