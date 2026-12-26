import onnx
from onnx import helper
d = '/home/w/cann92/work/osor/'
for tag, idx in (('s002', 2), ('s003', 3), ('s005', 5)):
    mm = onnx.load(d + 'osor_encoder_fp32.onnx')
    nm = mm.graph.node[idx].output[0]
    mm.graph.ClearField('output')
    mm.graph.output.append(helper.make_tensor_value_info(nm, 1, None))
    onnx.save(mm, d + 'enc_%s.onnx' % tag)
    print(tag, idx, nm)
