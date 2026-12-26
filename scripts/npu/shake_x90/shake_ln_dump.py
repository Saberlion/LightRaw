import onnx
from onnx import helper, numpy_helper
m = onnx.load('/home/w/cann92/work/shake/shake_fix_sim.onnx')
by = {n.name: n for n in m.graph.node}
names = [n.name for n in m.graph.node if '/decoder_level1/decoder_level1.0/norm1/' in n.name]
print(len(names))
for n in m.graph.node:
    if '/decoder_level1/decoder_level1.0/norm1/' in n.name:
        print(n.name, '|', n.op_type, '| in:', list(n.input), '| out:', list(n.output))
print('--- attrs of ReduceMean')
