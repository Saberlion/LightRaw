import numpy as np
t = '/mnt/c/workspace/LightRaw/tmp-npu/osor/'
c = np.load(t + 'e2e_cnpu.npy').astype(np.float32)
c.tofile(t + 'e2e_cnpu.bin')
print('written', c.shape)
