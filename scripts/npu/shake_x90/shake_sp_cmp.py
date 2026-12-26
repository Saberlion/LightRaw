import numpy as np
t = '/mnt/c/workspace/LightRaw/tmp-npu/'
def cos(a,b):
    a=a.astype(np.float64).ravel(); b=b.astype(np.float64).ravel(); return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
r = np.fromfile('/home/w/cann92/work/shake/sp_e1_ref.bin', np.float32)
for p, ref in (('sp_e1','/home/w/cann92/work/shake/sp_e1_ref.bin'),('sp_e3','/home/w/cann92/work/shake/sp_e3_ref.bin'),('sp_d1','/home/w/cann92/work/shake/sp_d1_ref.bin')):
    d = np.fromfile(t + 'dev_' + p + '.bin', np.float32); rr = np.fromfile(ref, np.float32)
    print(p, 'n', d.size, rr.size, 'cos %.6f maxdiff %.4f mean %.5f' % (cos(d,rr), float(np.abs(d-rr).max()), float(np.abs(d-rr).mean())))
