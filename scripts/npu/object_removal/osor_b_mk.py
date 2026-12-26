import onnx
from onnx import helper, shape_inference
d = '/home/w/cann92/work/osor/'
m = onnx.load(d + 'osor_encoder_fp32_b.onnx')
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [x.dim_value for x in v.type.tensor_type.shape.dim] for v in list(inf.graph.value_info) + list(inf.graph.output)}
for tag, nm in (('b120','val_328'), ('b150','conv2d_22'), ('b210','add_10')):
    mm = onnx.load(d + 'osor_encoder_fp32_b.onnx')
    mm.graph.ClearField('output')
    mm.graph.output.append(helper.make_tensor_value_info(nm, 1, sh[nm]))
    onnx.save(mm, d + 'enc_%s.onnx' % tag)
    print(tag, nm, sh[nm])
