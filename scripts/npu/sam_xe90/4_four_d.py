"""Replace the 5-D/6-D Transposes of the SAM ViT-b encoder with 4-D ones.

The XE90 device compiler does not support permutes on ranks 5 and 6 (its log
says "AscendCPermuteOpBuilder::CheckSupported: order list error"). Every such
node splits the graph, and once there are more than 9 NPU partitions the
device rolls the whole model back to the CPU ("Partition of type: NPUCL is
more than 9, will rollback to CPU"). Each permute here only swaps two axes,
so it can be expressed as Reshape -> 4-D Transpose -> Reshape:

  qkv heads   [25,196,3,12,64]  perm [2,0,3,1,4]  -> [3,12,25*196,64]
               (two 4-D transposes, see below)
  attn out    [25,12,14,14,64] perm [0,2,3,1,4]  -> [25,14,14,12,64]
  window shift [1,5,14,5,14,768] perm [0,1,3,2,4,5] -> [1,5,5,14,14,768]

usage: 4_four_d.py <in.onnx> <out.onnx>"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
model = onnx.load(src)
inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
          for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
for init in model.graph.initializer:
    shapes.setdefault(init.name, list(init.dims))
nodes = list(model.graph.node)
new_nodes, new_inits, drop = [], [], set()
counter = [0]


def shape_init(values):
    counter[0] += 1
    name = "/four_d/shape_%d" % counter[0]
    new_inits.append(numpy_helper.from_array(np.array(values, np.int64), name))
    return name


def replace(node, steps):
    """steps: list of ("R", shape) or ("T", perm) applied to the node's input; the last output is the node's output."""
    cur = node.input[0]
    for index, (kind, value) in enumerate(steps):
        counter[0] += 1
        out = node.output[0] + "_s%d" % index
        if kind == "R":
            new_nodes.append(helper.make_node("Reshape", [cur, shape_init(value)], [out], name=node.name + "_s%d" % index))
        else:
            new_nodes.append(helper.make_node("Transpose", [cur], [out], perm=value, name=node.name + "_s%d" % index))
        cur = out
    new_nodes[-1].output[0] = node.output[0]
    drop.add(node.name)


done = {"qkv": 0, "attn_out": 0, "window_shift": 0}
for n in nodes:
    if n.op_type != "Transpose":
        continue
    perm = list(next(a for a in n.attribute if a.name == "perm").ints)
    shape = shapes.get(n.input[0])
    if shape is None:
        raise SystemExit("no shape for " + n.input[0])
    if len(shape) == 5 and perm == [2, 0, 3, 1, 4]:
        b, hw, heads, h, d = shape
        # R [b,hw,3,hd] -> T(1,0,2) -> [3,b*hw,hd] -> R [3,b,hw,hd] -> R [3*b,hw,hd] -> T(0,2,1,3) -> R [3,b,hd,hw,d]
        replace(n, [("R", [b, hw, heads, h * d]), ("T", [2, 0, 1, 3]), ("R", [heads, b, hw, h * d]), ("R", [heads * b, hw, h, d]), ("T", [0, 2, 1, 3]),
                    ("R", [heads, b, h, hw, d])])
        done["qkv"] += 1
    elif len(shape) == 5 and perm == [0, 2, 3, 1, 4]:
        b, h, r, c, d = shape
        # [b,h,r*c,d] -> R [b,h,rc,d] -> T(0,2,1,3) -> [b,rc,h,d] -> R [b,r,c,h,d]
        replace(n, [("R", [b, h, r * c, d]), ("T", [0, 2, 1, 3]), ("R", [b, r, c, h, d])])
        done["attn_out"] += 1
    elif len(shape) == 6 and perm == [0, 1, 3, 2, 4, 5]:
        lead, big, rows, cols, small, channels = shape
        # R [p,q,r,s*cd] -> T(0,2,1,3) -> [p,r,q,s*cd] -> R [1,p,r,q,s,cd]
        replace(n, [("R", [big, rows, cols, small * channels]), ("T", [0, 2, 1, 3]),
                    ("R", [lead, big, cols, rows, small, channels])])
        done["window_shift"] += 1
print("rewritten:", done)
kept = [n for n in nodes if n.name not in drop]
pending = kept + new_nodes
order, produced = [], {i.name for i in list(model.graph.initializer) + new_inits} | {i.name for i in model.graph.input} | {o for n in nodes if n.op_type == "Constant" for o in n.output}
while pending:
    rest = []
    for n in pending:
        if all(i == "" or i in produced for i in n.input):
            order.append(n)
            produced.update(n.output)
        else:
            rest.append(n)
    if len(rest) == len(pending):
        raise SystemExit("cycle or missing producer at: " + ", ".join(n.name for n in rest[:3]))
    pending = rest
graph = helper.make_graph(order, model.graph.name, list(model.graph.input), list(model.graph.output),
                          initializer=[i for i in list(model.graph.initializer) + new_inits if i.name in {x for n in order for x in n.input}])
out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-sam-4d")
onnx.checker.check_model(out)
onnx.save(out, dst)
print("nodes", len(nodes), "->", len(order))
