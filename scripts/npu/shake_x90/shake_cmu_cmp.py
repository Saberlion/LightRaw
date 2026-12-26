import numpy as np
t = '/mnt/c/workspace/LightRaw/tmp-npu/'; d = '/home/w/cann92/work/shake/'
y = np.fromfile(t + 'out_cmu.bin', np.float32); g = np.fromfile(d + 'fix/golden_0.bin', np.float32)
a=y.astype(np.float64).ravel(); b=g.astype(np.float64).ravel()
print('unshared X90 NPU vs golden: cos %.6f maxdiff %.4f mean %.5f | min %.2f max %.2f' % (float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))), float(np.abs(y-g).max()), float(np.abs(y-g).mean()), float(y.min()), float(y.max())))
