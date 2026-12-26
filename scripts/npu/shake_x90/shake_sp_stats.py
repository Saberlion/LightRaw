import numpy as np
t = '/mnt/c/workspace/LightRaw/tmp-npu/'
for p in ('sp_e1','sp_e3','sp_d1'):
    d = np.fromfile(t + 'dev_' + p + '.bin', np.float32)
    print(p, 'NPU min/max', float(d.min()), float(d.max()), 'sat65504', int((np.abs(d) >= 65504).sum()), '/', d.size, 'nan', int(np.isnan(d).sum()))
import onnx
m = onnx.load('/home/w/cann92/work/shake/shake_x90_cm.onnx')
import re
for i, n in enumerate(m.graph.node):
    if i < 240 and ('encoder_level1.0/' in n.name or 'encoder_level1.1/' in n.name):
        print(i, n.op_type, n.name[-50:], '->', n.output[0][-40:])
