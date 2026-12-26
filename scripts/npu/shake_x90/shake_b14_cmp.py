import numpy as np
t = '/mnt/c/workspace/LightRaw/tmp-npu/'; d = '/home/w/cann92/work/shake/'
def cos(a,b):
    a=a.astype(np.float64).ravel(); b=b.astype(np.float64).ravel(); return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
for p in ('tk_b1','tk_b2','tk_b3','tk_b4'):
    x = np.fromfile(t + 'dev_' + p + '.bin', np.float32); r = np.fromfile(d + p + '_ref.bin', np.float32)
    print(p, 'cos %.6f maxdiff %.4f mean %.5f | NPU min %.2f max %.2f | sat65504 %d' % (cos(x,r), float(np.abs(x-r).max()), float(np.abs(x-r).mean()), float(x.min()), float(x.max()), int((np.abs(x)>=65504).sum())))
