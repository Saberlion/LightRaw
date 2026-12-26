import onnx, collections
for f in ('osor_encoder_fp32.onnx', 'osor_decoder_fp32.onnx', 'osor_encoder_fp32_b.onnx', 'osor_decoder_fp32_b.onnx'):
    m = onnx.load('/home/w/cann92/work/osor/' + f)
    inits = {i.name for i in m.graph.initializer}
    cnt = collections.Counter()
    for n in m.graph.node:
        for x in n.input:
            if x in inits:
                cnt[x] += 1
    shared = {k: v for k, v in cnt.items() if v > 1}
    print(f, 'inits', len(inits), 'shared', len(shared), 'max use', max(cnt.values()) if cnt else 0, list(shared.items())[:5])
