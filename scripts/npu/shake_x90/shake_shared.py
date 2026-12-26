import onnx, collections
import numpy as np
from onnx import numpy_helper
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
imap = {i.name: i for i in m.graph.initializer}
cnt = collections.Counter()
for n in m.graph.node:
    for x in n.input:
        if x in imap: cnt[x] += 1
shared = {k: v for k, v in cnt.items() if v > 1}
print('total inits', len(imap), 'shared', len(shared))
big = []
for k, v in shared.items():
    i = imap[k]
    a = numpy_helper.to_array(i)
    sz = a.size
    if sz > 100:
        big.append((sz, v, k))
big.sort(reverse=True)
for sz, v, k in big[:25]:
    print(sz, 'used', v, k[:90])
print('shared big count', len(big))
