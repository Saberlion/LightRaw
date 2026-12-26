import numpy as np
d = np.fromfile('/mnt/c/workspace/LightRaw/tmp-npu/shake_ln_dev.bin', np.float32)
r = np.fromfile('/home/w/cann92/work/shake/shake_ln_ref.bin', np.float32)
def cos(a,b):
    a=a.astype(np.float64).ravel(); b=b.astype(np.float64).ravel(); return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
print('LN micro NPU vs ORT: cos %.6f maxdiff %.4f mean %.5f nan %d' % (cos(d,r), float(np.abs(d-r).max()), float(np.abs(d-r).mean()), int(np.isnan(d).sum())))
print('NPU min/max', float(d.min()), float(d.max()), ' ref', float(r.min()), float(r.max()))
