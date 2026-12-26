import onnx
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
for i in (4, 232, 462, 920, 2048, 2093, 2657, 2702, 3266, 3642, 3644):
    n = m.graph.node[i]
    print(i, n.op_type, n.name[:60], '->', n.output[0][:70])
print('input', m.graph.input[0].name, 'output', m.graph.output[0].name)
