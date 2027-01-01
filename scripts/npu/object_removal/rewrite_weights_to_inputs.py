"""Promote constant MatMul weights to graph input ports (ModelCapsule q8_grouped_omc
technique). The Mate 80 LLMLoraAFusionPass crashes on the UNet; LoRA requires constant
weights, so input-port weights may make the pass skip. This tests RESTORE only.
usage: rewrite_weights_to_inputs.py <in.onnx> <out.onnx>
"""
import sys
import onnx
from onnx import helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
inits = {i.name: i for i in g.initializer}
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
sh = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
      for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
for i in g.initializer:
    sh.setdefault(i.name, list(i.dims))
existing_in = {i.name for i in g.input}
promoted = []
for n in g.node:
    if n.op_type == "MatMul" and len(n.input) >= 2:
        b = n.input[1]
        if b in inits and b not in existing_in and len(sh.get(b, [])) == 2:
            it = inits[b]
            vi = helper.make_tensor_value_info(b, it.data_type, sh[b])
            g.input.append(vi)
            existing_in.add(b)
            promoted.append(b)
# remove promoted initializers
keep = [i for i in g.initializer if i.name not in set(promoted)]
del g.initializer[:]
g.initializer.extend(keep)
del g.value_info[:]
onnx.save(m, dst)
print(f"promoted {len(promoted)} MatMul weights to input ports; inputs now {len(g.input)}")