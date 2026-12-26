import numpy as np
d = np.fromfile('/mnt/c/workspace/LightRaw/tmp-npu/osor/dev_inst.bin', np.float32)
r = np.fromfile('/mnt/c/workspace/LightRaw/tmp-npu/osor/inst_ref.bin', np.float32)
a = d.astype(np.float64); b = r.astype(np.float64)
print('inst micro NPU vs ORT: cos %.6f maxdiff %.4f nan %d' % (float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))), float(np.abs(d-r).max()), int(np.isnan(d).sum())))
print('NPU mean/std', float(d.mean()), float(d.std()), 'ORT mean/std', float(r.mean()), float(r.std()))
