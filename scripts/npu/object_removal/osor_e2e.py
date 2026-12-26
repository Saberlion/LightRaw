import numpy as np, onnxruntime as ort, math
ort.set_default_logger_severity(3)
t = '/mnt/c/workspace/LightRaw/tmp-npu/osor/'
d = '/home/w/cann92/work/osor/'
LATENT_SCALE = 0.13025
TIMESTEP = 400
start, end = math.sqrt(0.00085), math.sqrt(0.012)
SIGNAL = 1.0
for tt in range(TIMESTEP + 1):
    SIGNAL *= 1.0 - (start + (end - start) * tt / 999.0) ** 2
signal, noise_s = math.sqrt(SIGNAL), math.sqrt(1.0 - SIGNAL)
print('SIGNAL', SIGNAL, 'signal', signal, 'noise', noise_s)

rng = np.random.default_rng(1234)
noise = rng.standard_normal((1,4,96,96)).astype(np.float32)
hole = np.zeros((96,96), np.float32); hole[30:62, 28:60] = 1.0

unet = ort.InferenceSession(d + 'osor_sdxl_unet_q8.onnx', providers=['CPUExecutionProvider'])
dec = ort.InferenceSession(d + 'osor_decoder_fp32.onnx', providers=['CPUExecutionProvider'])

def pipeline(enc_out):
    latent = (enc_out.reshape(1,4,96,96) * LATENT_SCALE).astype(np.float32)
    noisy = (signal * latent + noise_s * noise).astype(np.float32)
    inp = np.zeros((1,9,96,96), np.float32)
    inp[:, :4] = noisy; inp[:, 4] = hole; inp[:, 5:] = latent
    out = unet.run(None, {'input': inp})[0]
    alpha = 1.0 / (1.0 + np.exp(-out[:, 4]))
    pred = (noisy - noise_s * out[:, :4]) / signal
    cleaned = (latent + (pred - latent) * alpha[:, None] if False else (latent + (pred - latent) * alpha)) / LATENT_SCALE
    return cleaned.astype(np.float32)

ref = np.fromfile(t + 'enc_ref16.bin', np.float32).reshape(1,4,96,96)
npu = np.fromfile(t + 'dev_encb.bin', np.float32).reshape(1,4,96,96)
c_ref = pipeline(ref); c_npu = pipeline(npu)
np.save(t + 'e2e_cref.npy', c_ref); np.save(t + 'e2e_cnpu.npy', c_npu)
def cos(a,b):
    a=a.astype(np.float64).ravel(); b=b.astype(np.float64).ravel(); return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
print('cleaned (unet input to decoder): cos %.6f maxdiff %.4f' % (cos(c_ref, c_npu), float(np.abs(c_ref-c_npu).max())))
i_ref = dec.run(None, {'input': c_ref})[0]; i_npu = dec.run(None, {'input': c_npu})[0]
print('final image: cos %.6f maxdiff %.4f mean %.5f' % (cos(i_ref, i_npu), float(np.abs(i_ref-i_npu).max()), float(np.abs(i_ref-i_npu).mean())))
np.save(t + 'e2e_iref.npy', i_ref)
