import onnx, onnxruntime as ort, numpy as np
from onnx import helper
d = '/home/w/cann92/work/osor/'; t = '/mnt/c/workspace/LightRaw/tmp-npu/osor/'
m = onnx.load(d + 'osor_encoder_fp32.onnx')
for tag, idx in (('p030', 30), ('p120', 120), ('p150', 150), ('p210', 210)):
    nm = m.graph.node[idx].output[0]
    mm = onnx.load(d + 'osor_encoder_fp32.onnx')
    mm.graph.ClearField('output')
    mm.graph.output.append(helper.make_tensor_value_info(nm, 1, None))
    onnx.save(mm, d + 'enc_%s.onnx' % tag)
    print(tag, idx, nm)
