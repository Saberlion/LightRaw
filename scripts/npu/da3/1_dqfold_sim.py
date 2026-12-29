"""DA3 preprocessing step 1+2: fold the 96 DequantizeLinear weights into fp32
initializers, then onnxsim with the static 518x518 input."""
import sys

import numpy as np
import onnx
from onnx import numpy_helper

sys.setrecursionlimit(200000)
src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
inits = {i.name: i for i in g.initializer}
new_inits = []
folded = 0
for n in g.node:
    if n.op_type != "DequantizeLinear":
        continue
    axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
    q = numpy_helper.to_array(inits[n.input[0]]).astype(np.float32)
    s = numpy_helper.to_array(inits[n.input[1]]).astype(np.float32)
    assert len(n.input) == 2, (n.name, n.input)
    shape = [1] * q.ndim
    shape[axis] = s.size
    w = q * s.reshape(shape)
    new_inits.append(numpy_helper.from_array(np.ascontiguousarray(w), n.output[0]))
    folded += 1
keep = [n for n in g.node if n.op_type != "DequantizeLinear"]
g.ClearField("node")
g.node.extend(keep)
g.initializer.extend(new_inits)
onnx.save(m, dst.replace(".onnx", "_raw.onnx"))
print("folded", folded, "DQ nodes; nodes now", len(g.node))
# onnxsim
import onnxsim  # noqa: E402

model, ok = onnxsim.simplify(m, overwrite_input_shapes={"image": [1, 3, 518, 518]})
print("onnxsim ok", ok, "nodes", len(model.graph.node))
onnx.save(model, dst)
