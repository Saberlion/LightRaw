import numpy as np, onnx, onnxruntime as ort
from onnx.utils import extract_model
d = '/home/w/cann92/work/shake/'
outs = {'tk_pe': '/patch_embed/proj/Conv_output_0', 'tk_ln': '/encoder_level1/encoder_level1.0/norm2/Add_1_output_0', 'tk_b0': '/encoder_level1/encoder_level1.0/Add_output_0'}
x = np.fromfile(d + 'fix/input.bin', np.float32).reshape(1,3,384,384)
for tag, oname in outs.items():
    extract_model(d + 'shake_x90_cm.onnx', d + tag + '.onnx', ['input'], [oname], check_model=False)
    y = ort.InferenceSession(d + tag + '.onnx', providers=['CPUExecutionProvider']).run(None, {'input': x})[0]
    y.astype(np.float32).tofile(d + tag + '_ref.bin')
    print(tag, y.shape, 'min %.2f max %.2f' % (float(y.min()), float(y.max())), 'abs>1000:', int((np.abs(y)>1000).sum()))
