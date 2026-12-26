"""X90: the four stride-2 3x3 encoder convs are pathologically slow (~668 ms
for Conv_9588 vs 6 ms on XE90) while stride-1 convs are fine. Replace each by
  Conv(stride 1, same pads/weights)  ->  Slice(steps=2 on H,W)
which computes exactly the same values (only every other output of the dense
conv is kept).

usage: 6_x90_stride2_strided.py <in.onnx> <out.onnx>"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
inits = {i.name: i for i in m.graph.initializer}
new_nodes, new_inits = [], []
count = 0
for n in m.graph.node:
    if n.op_type != "Conv":
        new_nodes.append(n)
        continue
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    if a.get("strides") != [2, 2] or a.get("pads") != [0, 0, 0, 0]:
        new_nodes.append(n)
        continue
    # output shape from the original stride-2 conv: infer from the next consumer shape is not
    # available here; resolve via shape inference passes done by the caller's model value_info.
    count += 1
    tag = "x90s2_%d" % count
    outn = n.output[0]
    # stride 1
    for x in n.attribute:
        if x.name == "strides":
            del x.ints[:]
            x.ints.extend([1, 1])
    n.output[0] = tag + "_dense"
    new_nodes.append(n)
    # slice: every 2nd element along H,W (output dims come from the dense output's shape)
    # dense output size = (in + 2*pad - 3) + 1; we use dynamic ends via large sentinel.
    big = 1000000
    for nm, val in (("starts", [0, 0, 0, 0]), ("ends", [big, big, big, big]), ("axes", [0, 1, 2, 3]), ("steps", [1, 1, 2, 2])):
        new_inits.append(numpy_helper.from_array(np.array(val, np.int64), tag + "_" + nm))
    new_nodes.append(helper.make_node("Slice", [tag + "_dense", tag + "_starts", tag + "_ends", tag + "_axes", tag + "_steps"],
                                      [outn], name=tag + "_slice"))
m.graph.ClearField("node")
m.graph.node.extend(new_nodes)
m.graph.initializer.extend(new_inits)
onnx.save(m, dst)
print("rewrote", count, "stride-2 convs")
