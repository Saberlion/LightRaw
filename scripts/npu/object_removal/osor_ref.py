import numpy as np, onnxruntime as ort
ort.set_default_logger_severity(3)
d = '/home/w/cann92/work/osor/'; t = '/mnt/c/workspace/LightRaw/tmp-npu/osor/'
enc_in = np.fromfile(t + 'enc_in.bin', np.float32).reshape(1,3,768,768)
dec_in = np.fromfile(t + 'dec_in.bin', np.float32).reshape(1,4,96,96)
for tag, m16, m32, x in (('enc', 'osor_sdxl_encoder_fp16.onnx', 'osor_encoder_fp32.onnx', enc_in), ('dec', 'osor_sdxl_decoder_fp16.onnx', 'osor_decoder_fp32.onnx', dec_in)):
    a = ort.InferenceSession(d + m16, providers=['CPUExecutionProvider']).run(None, {'input': x})[0]
    b = ort.InferenceSession(d + m32, providers=['CPUExecutionProvider']).run(None, {'input': x})[0]
    a.astype(np.float32).tofile(t + tag + '_ref16.bin'); b.astype(np.float32).tofile(t + tag + '_ref32.bin')
    print(tag, 'ref shapes', a.shape, 'fp16 min/max', float(a.min()), float(a.max()))
