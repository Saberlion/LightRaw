import onnx
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
for i, n in enumerate(m.graph.node):
    if i < 240 and ('encoder_level1.1/' in n.name) and (n.op_type == 'Add'):
        print(i, n.name, '->', n.output[0])
