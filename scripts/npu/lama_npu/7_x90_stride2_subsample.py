"""X90: stride-2 3x3 convs are pathologically slow (~668 ms for Conv_9588 vs
6 ms on XE90). A stride-2 conv equals a stride-1 conv on the same (pre-padded)
input followed by taking every other output. A strided Slice is NOT supported
on the X90 (`executor_strided_slice_dcache` fails 0x56060020), so the
subsample is done with Reshape -> Slice(index 0 of a size-2 axis) -> Reshape,
using only <=3-D shapes:

  dense [1,C,2h,2w] -> Reshape [C*h,2,2w] -> Slice axis 1 [0:1] -> Reshape [C,h,2w]
        -> Reshape [C*h*w,2] -> Slice axis 1 [0:1] -> Reshape [C,h,w] -> [1,C,h,w]

usage: 7_x90_stride2_subsample.py <in.onnx> <out.onnx>"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
          for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
new_nodes, new_inits = [], []
count = 0


def init(name, arr, dtype=np.int64):
    new_inits.append(numpy_helper.from_array(np.array(arr, dtype), name))
    return name


for n in m.graph.node:
    if n.op_type != "Conv":
        new_nodes.append(n)
        continue
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    if a.get("strides") != [2, 2] or a.get("pads") != [0, 0, 0, 0]:
        new_nodes.append(n)
        continue
    out_shape = shapes[n.output[0]]
    N, C, h, w = out_shape
    Hd, Wd = 2 * h, 2 * w
    count += 1
    tag = "x90s2b_%d" % count
    outn = n.output[0]
    for x in n.attribute:
        if x.name == "strides":
            del x.ints[:]
            x.ints.extend([1, 1])
    n.output[0] = tag + "_dense"
    new_nodes.append(n)
    cur = tag + "_dense"
    steps = [
        ("r1", [C * h, 2, Wd]),
        ("r2", [C, h, Wd]),
        ("r3", [C * h * w, 2]),
        ("r4", [C, h, w]),
        ("r5", [N, C, h, w]),
    ]
    # Reshape to expose the H parity axis
    sn = init(tag + "_s1", steps[0][1])
    new_nodes.append(helper.make_node("Reshape", [cur, sn], [tag + "_r1"], name=tag + "_r1n"))
    st = init(tag + "_st", [0]); en = init(tag + "_en", [1]); ax = init(tag + "_ax", [1])
    new_nodes.append(helper.make_node("Slice", [tag + "_r1", st, en, ax], [tag + "_s1t"], name=tag + "_slice1"))
    sn = init(tag + "_s2", steps[1][1])
    new_nodes.append(helper.make_node("Reshape", [tag + "_s1t", sn], [tag + "_r2"], name=tag + "_r2n"))
    sn = init(tag + "_s3", steps[2][1])
    new_nodes.append(helper.make_node("Reshape", [tag + "_r2", sn], [tag + "_r3"], name=tag + "_r3n"))
    st2 = init(tag + "_st2", [0]); en2 = init(tag + "_en2", [1]); ax2 = init(tag + "_ax2", [1])
    new_nodes.append(helper.make_node("Slice", [tag + "_r3", st2, en2, ax2], [tag + "_s2t"], name=tag + "_slice2"))
    sn = init(tag + "_s4", steps[3][1])
    new_nodes.append(helper.make_node("Reshape", [tag + "_s2t", sn], [tag + "_r4"], name=tag + "_r4n"))
    sn = init(tag + "_s5", steps[4][1])
    new_nodes.append(helper.make_node("Reshape", [tag + "_r4", sn], [outn], name=tag + "_r5n"))
m.graph.ClearField("node")
m.graph.node.extend(new_nodes)
m.graph.initializer.extend(new_inits)
onnx.save(m, dst)
print("rewrote", count, "stride-2 convs (reshape+slice subsample)")
