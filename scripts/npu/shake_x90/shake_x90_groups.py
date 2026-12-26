import onnx, collections
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
print('inputs', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print('outputs', [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
# count nodes per top-level name prefix
cnt = collections.Counter()
for n in m.graph.node:
    nm = n.name
    if nm.startswith('/'):
        parts = nm.split('/')
        key = parts[1] if len(parts) > 1 else nm
    else:
        key = nm.split('_')[0]
    cnt[key] += 1
for k, v in cnt.most_common(15):
    print(k, v)
# find index ranges of top-level groups
last = None
for i, n in enumerate(m.graph.node):
    key = n.name.split('/')[1] if n.name.startswith('/') and len(n.name.split('/'))>1 else n.name.split('_')[0]
    if key != last:
        print('idx', i, '->', key)
        last = key
