import numpy as np
t = '/mnt/c/workspace/LightRaw/tmp-npu/'
def cos(a,b):
    a=a.astype(np.float64).ravel(); b=b.astype(np.float64).ravel(); return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
for tag in ('erf','gain'):
    d = np.fromfile(t + tag + '_out.bin', np.float32); r = np.fromfile(t + tag + '_ref.bin', np.float32)
    print(tag, 'n', d.size, 'cos %.6f maxdiff %.4f mean %.5f nan %d' % (cos(d,r), float(np.abs(d-r).max()), float(np.abs(d-r).mean()), int(np.isnan(d).sum())))
