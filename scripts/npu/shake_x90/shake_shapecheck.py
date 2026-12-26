import onnx
from onnx import shape_inference
m = onnx.load('/home/w/cann92/work/shake/shake_fix_sim.onnx')
inf = shape_inference.infer_shapes(m)
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
cnt = 0
for n in m.graph.node:
    if 'ReduceMean' in n.name and ('decoder_level1.0/attn/norm/' in n.name or 'decoder_level1.0/norm1' in n.name):
        print(n.name, n.op_type, 'in', sh.get(n.input[0]), 'axes', [a.ints for a in n.attribute if a.name == 'axes'], 'out', sh.get(n.output[0]))
        cnt += 1
        if cnt > 8: break
for n in m.graph.node:
    if 'decoder_level1.0/ffn/Mul_1_gain' in n.name:
        print(n.name, n.op_type, 'in', sh.get(n.input[0]), sh.get(n.input[1]), 'out', sh.get(n.output[0]))
