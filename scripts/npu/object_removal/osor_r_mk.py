import onnx
from onnx import helper
d = '/home/w/cann92/work/osor/'
for tag, idx in (('r001', 1), ('r004', 4), ('r006', 6), ('r007', 7), ('r008', 8)):
    mm = onnx.load(d + 'osor_encoder_fp32.onnx')
    nm = mm.graph.node[idx].output[0]
    mm.graph.ClearField('output')
    mm.graph.output.append(helper.make_tensor_value_info(nm, 1, None))
    onnx.save(mm, d + 'enc_%s.onnx' % tag)
    print(tag, idx, nm)
