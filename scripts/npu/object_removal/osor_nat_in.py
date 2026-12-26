import numpy as np
from PIL import Image
p = '/mnt/c/workspace/LightRaw/docs/store-listing/assets/2in1/promo-2.jpg'
im = Image.open(p).convert('RGB')
w, h = im.size
print('img', w, h)
s = min(w, h)
l = (w - s)//2; t = (h - s)//2
im = im.crop((l, t, l+s, t+s)).resize((768, 768), Image.LANCZOS)
a = np.asarray(im).astype(np.float32) / 255.0
x = (a * 2.0 - 1.0).transpose(2,0,1)[None].astype(np.float32)
x.tofile('/mnt/c/workspace/LightRaw/tmp-npu/osor/enc_nat.bin')
print('nat input', x.shape, float(x.min()), float(x.max()))
