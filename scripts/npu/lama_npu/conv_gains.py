"""Print weight magnitudes of every Conv / ConvTranspose in a model, sorted by gain.
usage: conv_gains.py <model.onnx>"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper

m = onnx.load(sys.argv[1])
inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
rows = []
for i, n in enumerate(m.graph.node):
    if n.op_type not in ("Conv", "ConvTranspose"):
        continue
    w = inits[n.input[1]].astype(np.float64)
    gain = np.abs(w).sum(axis=tuple(range(1, w.ndim)))  # max output per unit input (L1)
    rows.append((float(gain.max()), i, n.name, w.shape, float(np.abs(w).max())))
rows.sort(reverse=True)
for gain, i, name, shape, wmax in rows[:12]:
    print("idx %4d %-28s shape %-18s L1-gain max %10.1f  |w|max %.3g" % (i, name, shape, gain, wmax))
print("...")
for gain, i, name, shape, wmax in rows[-4:]:
    print("idx %4d %-28s shape %-18s L1-gain max %10.1f  |w|max %.3g" % (i, name, shape, gain, wmax))
