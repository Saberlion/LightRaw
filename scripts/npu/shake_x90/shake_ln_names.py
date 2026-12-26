import onnx, collections
m = onnx.load('/home/w/cann92/work/shake/shake_fix_sim.onnx')
sfx = collections.Counter()
for n in m.graph.node:
    if '/norm' in n.name or '/norm1/' in n.name or '/norm2/' in n.name:
        sfx[(n.op_type, n.name.rsplit('/',1)[-1])] += 1
for k, v in sfx.most_common(30): print(v, k)
print('---names sample')
for n in m.graph.node:
    if '/encoder_level1/encoder_level1.0/norm2/' in n.name or '/decoder_level1/decoder_level1.0/attn/norm/' in n.name:
        print(n.op_type, n.name.split('/')[-1])
