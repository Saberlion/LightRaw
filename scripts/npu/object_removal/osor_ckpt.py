import numpy as np, onnx, onnxruntime as ort
from onnx import helper, shape_inference
d = '/home/w/cann92/work/osor/'; t = '/mnt/c/workspace/LightRaw/tmp-npu/osor/'
m = onnx.load(d + 'osor_encoder_fp32.onnx')
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
idx = [8, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 220]
names = [m.graph.node[i].output[0] for i in idx]
outs = [helper.make_tensor_value_info(nm, 1, sh[nm]) for nm in names]
m.graph.ClearField('output'); m.graph.output.extend(outs)
onnx.save(m, d + 'enc_ckpt.onnx')
x = np.fromfile(t + 'enc_in.bin', np.float32).reshape(1,3,768,768)
y = ort.InferenceSession(d + 'enc_ckpt.onnx', providers=['CPUExecutionProvider']).run(None, {'input': x})
for i, nm in enumerate(names):
    y[i].astype(np.float32).tofile(t + 'ck_%02d_ref.bin' % i)
    print(i, idx[i], nm[:40], y[i].shape)
