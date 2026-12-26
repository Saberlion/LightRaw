import numpy as np
t='/mnt/c/workspace/LightRaw/tmp-npu/osor/'
i_ref = np.load(t+'e2e_iref.npy').astype(np.float64).ravel()
d = np.fromfile(t+'dev_e2e.bin', np.float32).astype(np.float64).ravel()
def cos(a,b): return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
print('full NPU (enc NPU -> unet ORT -> dec NPU) vs full ORT: cos %.6f maxdiff %.4f mean %.5f' % (cos(i_ref,d), float(np.abs(i_ref-d).max()), float(np.abs(i_ref-d).mean())))
