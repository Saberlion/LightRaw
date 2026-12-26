import onnx, collections, re
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
print('nodes', len(m.graph.node), 'inits', len(m.graph.initializer))
c = collections.Counter(n.op_type for n in m.graph.node)
print(c.most_common(20))
names = collections.Counter(n.name.split('_')[0] for n in m.graph.node)
print(list(names.items())[:20])
for i, n in enumerate(m.graph.node[:40]):
    print(i, n.op_type, n.name[:70], '->', n.output[0][:36])
