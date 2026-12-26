import numpy as np, onnxruntime as ort
ort.set_default_logger_severity(3)
d = '/home/w/cann92/work/shake/'
x = np.fromfile(d + 'fix/input.bin', np.float32).reshape(1,3,384,384)
y = ort.InferenceSession(d + 'shake_x90_cm_u.onnx', providers=['CPUExecutionProvider']).run(None, {'input': x})[0]
g = np.fromfile(d + 'fix/golden_0.bin', np.float32)
a=y.astype(np.float64).ravel(); b=g.astype(np.float64).ravel()
print('unshared ORT vs golden: cos %.8f maxdiff %.6f' % (float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))), float(np.abs(y.reshape(g.shape)-g).max())))
