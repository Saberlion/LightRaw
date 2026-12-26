import numpy as np
t='/mnt/c/workspace/LightRaw/tmp-npu/'; d='/home/w/cann92/work/shake/'
x=np.fromfile(t+'out_ctx.bin',np.float32); r=np.fromfile(d+'mm_ctx_ref.bin',np.float32)
a=x.astype(np.float64).ravel(); b=r.astype(np.float64).ravel()
print('mm_ctx (nodes 53-59, norm2->mm1): cos %.6f maxdiff %.4f mean %.5f min %.2f max %.2f' % (float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))), float(np.abs(x-r).max()), float(np.abs(x-r).mean()), float(x.min()), float(x.max())))
