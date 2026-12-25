"""List Split nodes with a constant `split` attribute and the input dim they
split, for a shape-override feasibility check.
usage: birefnet_splits.py <model.onnx>"""
import sys

import onnx
from onnx import shape_inference

m = onnx.load(sys.argv[1])
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
vi = {v.name: v for v in list(inf.graph.value_info) + list(inf.graph.input)}
by_out = {o: n for n in m.graph.node for o in n.output}
inits = {i.name: i for i in m.graph.initializer}


def shape_of(name):
    if name in inits:
        return list(inits[name].dims)
    v = vi.get(name)
    if v is None:
        return None
    return [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]


def const_of(name):
    if name in inits:
        from onnx import numpy_helper

        return numpy_helper.to_array(inits[name])
    p = by_out.get(name)
    if p is not None and p.op_type == "Constant":
        for a in p.attribute:
            if a.name == "value":
                from onnx import numpy_helper

                return numpy_helper.to_array(a.t)
    return None


count = 0
for n in m.graph.node:
    if n.op_type != "Split":
        continue
    axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
    split = next((list(a.ints) for a in n.attribute if a.name == "split"), None)
    if split is None and len(n.input) > 1:
        c = const_of(n.input[1])
        split = None if c is None else [int(v) for v in c.reshape(-1)]
    if split is None:
        continue
    s = shape_of(n.input[0]) or []
    dim = None
    if s:
        ax = axis if axis >= 0 else axis + len(s)
        dim = s[ax]
    flag = "" if (isinstance(dim, int) and sum(split) == dim) else "  <-- constant split, not tied to a static input dim?"
    print("%-40s axis %d split sum %d input dim %s %s" % (n.name[-40:], axis, sum(split), dim, flag))
    count += 1
print("constant-split Split nodes:", count)
