import numpy as np
t = '/mnt/c/workspace/LightRaw/tmp-npu/'; d = '/home/w/cann92/work/shake/'
def cos(a,b):
    a=a.astype(np.float64).ravel(); b=b.astype(np.float64).ravel(); return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
for tag in ('rt','mat'):
    x = np.fromfile(t + 'out_' + tag + '.bin', np.float32); r = np.fromfile(d + 'mm_' + tag + '_ref.bin', np.float32)
    print(tag, 'cos %.6f maxdiff %.4f mean %.5f min %.2f max %.2f' % (cos(x,r), float(np.abs(x-r).max()), float(np.abs(x-r).mean()), float(x.min()), float(x.max())))
