import numpy as np, onnxruntime as ort
d = '/home/w/cann92/work/shake/'; t = '/mnt/c/workspace/LightRaw/tmp-npu/'
rng = np.random.default_rng(7)
xe = rng.standard_normal((1,16,64,64)).astype(np.float32)
xe.tofile(t + 'erf_in.bin')
ye = ort.InferenceSession(d + 'erf_micro.onnx', providers=['CPUExecutionProvider']).run(None, {'x': xe})[0]
ye.astype(np.float32).tofile(t + 'erf_ref.bin')
xg = (rng.standard_normal((288,2304,80)).astype(np.float32) * 0.1)
xg.tofile(t + 'gain_in.bin')
yg = ort.InferenceSession(d + 'gain_micro.onnx', providers=['CPUExecutionProvider']).run(None, {'x': xg})[0]
yg.astype(np.float32).tofile(t + 'gain_ref.bin')
print('inputs written', ye.shape, yg.shape)
