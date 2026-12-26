import onnx, re
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
for i, n in enumerate(m.graph.node):
    if 'encoder_level1.' in n.name and n.name.endswith('/Add'):
        print(i, n.name, '->', n.output[0])
