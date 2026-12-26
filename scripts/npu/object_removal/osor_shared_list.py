import onnx, collections
for f in ('osor_encoder_fp32_b.onnx', 'osor_decoder_fp32_b.onnx'):
    m = onnx.load('/home/w/cann92/work/osor/' + f)
    imap = {i.name: i for i in m.graph.initializer}
    cnt = collections.Counter()
    for n in m.graph.node:
        for x in n.input:
            if x in imap: cnt[x] += 1
    print('==', f)
    for k, v in cnt.items():
        if v > 1:
            i = imap[k]
            print('  ', k, 'used', v, 'dims', list(i.dims), 'dtype', i.data_type)
