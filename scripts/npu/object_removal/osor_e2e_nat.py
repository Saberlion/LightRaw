import numpy as np, onnxruntime as ort, math
ort.set_default_logger_severity(3)
t = '/mnt/c/workspace/LightRaw/tmp-npu/osor/'
d = '/home/w/cann92/work/osor/'
LATENT_SCALE = 0.13025
start, end = math.sqrt(0.00085), math.sqrt(0.012)
SIGNAL = 1.0
for tt in range(401):
    SIGNAL *= 1.0 - (start + (end - start) * tt / 999.0) ** 2
signal, noise_s = math.sqrt(SIGNAL), math.sqrt(1.0 - SIGNAL)
rng = np.random.default_rng(1234)
noise = rng.standard_normal((1,4,96,96)).astype(np.float32)
hole = np.zeros((96,96), np.float32); hole[30:62, 28:60] = 1.0

x = np.fromfile(t + 'enc_nat.bin', np.float32).reshape(1,3,768,768)
enc = ort.InferenceSession(d + 'osor_sdxl_encoder_fp16.onnx', providers=['CPUExecutionProvider'])
lat_ref = enc.run(None, {'input': x})[0]
lat_ref.astype(np.float32).tofile(t + 'nat_ref16.bin')
lat_npu = np.fromfile(t + 'nat_dev.bin', np.float32).reshape(1,4,96,96)
def cos(a,b):
    a=a.astype(np.float64).ravel(); b=b.astype(np.float64).ravel(); return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
print('encoder cos %.6f maxdiff %.4f' % (cos(lat_npu, lat_ref), float(np.abs(lat_npu-lat_ref).max())))
unet = ort.InferenceSession(d + 'osor_sdxl_unet_q8.onnx', providers=['CPUExecutionProvider'])
dec = ort.InferenceSession(d + 'osor_decoder_fp32.onnx', providers=['CPUExecutionProvider'])
def pipeline(enc_out):
    latent = (enc_out.reshape(1,4,96,96) * LATENT_SCALE).astype(np.float32)
    noisy = (signal * latent + noise_s * noise).astype(np.float32)
    inp = np.zeros((1,9,96,96), np.float32); inp[:, :4] = noisy; inp[:, 4] = hole; inp[:, 5:] = latent
    out = unet.run(None, {'input': inp})[0]
    alpha = 1.0 / (1.0 + np.exp(-out[:, 4]))
    pred = (noisy - noise_s * out[:, :4]) / signal
    cleaned = (latent + (pred - latent) * alpha) / LATENT_SCALE
    return cleaned.astype(np.float32)
c_ref = pipeline(lat_ref); c_npu = pipeline(lat_npu)
print('cleaned cos %.6f maxdiff %.4f' % (cos(c_ref, c_npu), float(np.abs(c_ref-c_npu).max())))
i_ref = dec.run(None, {'input': c_ref})[0]; i_npu = dec.run(None, {'input': c_npu})[0]
print('final image cos %.6f maxdiff %.4f mean %.5f' % (cos(i_ref, i_npu), float(np.abs(i_ref-i_npu).max()), float(np.abs(i_ref-i_npu).mean())))
np.save(t + 'nat_iref.npy', i_ref); np.save(t + 'nat_inpu.npy', i_npu)
e = np.abs(i_ref - i_npu) * 127.5  # raw *0.5*255 -> 0..255 scale
print('pixel |d| in 0..255: mean %.2f p99 %.1f max %.1f; frac>8: %.4f%%  frac>32: %.4f%%' % (e.mean(), np.percentile(e, 99), e.max(), 100.0*(e>8).mean(), 100.0*(e>32).mean()))
