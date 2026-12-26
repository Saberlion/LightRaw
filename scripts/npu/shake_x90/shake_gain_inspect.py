import onnx
from onnx import shape_inference
m = onnx.load('/home/w/cann92/work/shake/shake_fix_sim.onnx')
inf = shape_inference.infer_shapes(m)
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
prod = {o: n for n in m.graph.node for o in n.output}
inits = {i.name for i in m.graph.initializer}
for n in m.graph.node:
    if n.op_type == 'Mul' and n.name.endswith('_gain'):
        a, g = n.input
        p = prod.get(g)
        print('GAIN', n.name, 'act', sh.get(a), 'gain', sh.get(g), 'gain producer:', p.name if p else ('INIT' if g in inits else '?'), p.op_type if p else '')
        if p is not None:
            print('   producer inputs:', list(p.input), [sh.get(i) for i in p.input], 'attrs', [(x.name, x.ints if x.ints else x.i) for x in p.attribute])
        break
# count gain muls
print('gain muls', sum(1 for n in m.graph.node if n.op_type == 'Mul' and n.name.endswith('_gain')))
# LN count: nodes named '.../norm/ReduceMean' or norm1/norm2
lm = [n for n in m.graph.node if n.op_type == 'ReduceMean']
print('reducemean count', len(lm))
print('examples', [n.name for n in lm[:3]])
