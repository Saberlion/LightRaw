import onnx
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
for i in range(43, 82):
    n = m.graph.node[i]
    print(i, n.op_type, n.name[-60:], '->', n.output[0][-45:])
