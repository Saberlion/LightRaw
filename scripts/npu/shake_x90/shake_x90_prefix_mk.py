import numpy as np, onnx, onnxruntime as ort
from onnx.utils import extract_model
d = '/home/w/cann92/work/shake/'
outs = {'sp_e1': '/encoder_level1/encoder_level1.5/Add_output_0',
        'sp_e3': '/encoder_level3/encoder_level3.11/Add_output_0',
        'sp_d1': '/decoder_level1/decoder_level1.5/Add_1_output_0'}
x = np.fromfile(d + 'fix/input.bin', np.float32).reshape(1,3,384,384)
for tag, oname in outs.items():
    extract_model(d + 'shake_x90_cm.onnx', d + tag + '.onnx', ['input'], [oname], check_model=False)
    y = ort.InferenceSession(d + tag + '.onnx', providers=['CPUExecutionProvider']).run(None, {'input': x})[0]
    y.astype(np.float32).tofile(d + tag + '_ref.bin')
    print(tag, y.shape, float(y.min()), float(y.max()))
