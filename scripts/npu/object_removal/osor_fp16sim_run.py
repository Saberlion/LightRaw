import numpy as np, onnxruntime as ort
ort.set_default_logger_severity(3)
t = '/mnt/c/workspace/LightRaw/tmp-npu/osor/'
x = np.fromfile(t + 'enc_in.bin', np.float32).reshape(1,3,768,768)
s = ort.InferenceSession('/home/w/cann92/work/osor/osor_encoder_fp16sim.onnx', providers=['CPUExecutionProvider'])
y = s.run(None, {'input': x})[0].astype(np.float64).ravel()
r = np.fromfile(t + 'enc_ref32.bin', np.float32).astype(np.float64).ravel()
def cos(a,b): return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
print('ORT fp16-sim encoder vs fp32: cos %.6f maxdiff %.4f mean %.5f' % (cos(y,r), float(np.abs(y-r).max()), float(np.abs(y-r).mean())))
