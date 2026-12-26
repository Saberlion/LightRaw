import numpy as np, onnx
from onnx import helper, TensorProto
d = '/home/w/cann92/work/osor/'; t = '/mnt/c/workspace/LightRaw/tmp-npu/osor/'
m = onnx.load(d + 'osor_encoder_fp32.onnx')
new = []
for n in m.graph.node:
    new.append(n)
    outs = list(n.output)
    for i, o in enumerate(outs):
        if o == '':
            continue
        mid = o + '__f16'
        f32 = o + '__f32'
        n.output[i] = f32
        new.append(helper.make_node('Cast', [f32], [mid], name=o + '__cast16', to=TensorProto.FLOAT16))
        new.append(helper.make_node('Cast', [mid], [o], name=o + '__cast32', to=TensorProto.FLOAT))
m.graph.ClearField('node'); m.graph.node.extend(new)
onnx.save(m, d + 'osor_encoder_fp16sim.onnx')
print('fp16 sim model saved; nodes', len(new))
