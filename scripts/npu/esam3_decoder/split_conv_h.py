"""Split a padded 3x3 NCHW convolution into overlapping row-range convolutions.

Each branch reads the required one-row halo and adjusts only top/bottom padding;
outputs are concatenated along H. Weights and bias are duplicated per branch to
avoid shared-initializer rewrite bugs in the device compiler.

usage: split_conv_h.py <in.onnx> <out.onnx> --node /path/Conv [--parts 2] [--verify]
"""
import argparse

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--node", default="/segmentation_head/pixel_decoder/conv_layers.1/Conv")
    ap.add_argument("--parts", type=int, default=2, choices=(2, 4))
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    model = shape_inference.infer_shapes(onnx.load(a.src), check_type=False, strict_mode=False)
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    values = list(g.value_info) + list(g.input) + list(g.output)
    shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim] for v in values}
    target = next((n for n in g.node if n.name == a.node and n.op_type == "Conv"), None)
    if target is None:
        raise RuntimeError(f"target Conv not found: {a.node}")
    attrs = {x.name: x for x in target.attribute}
    pads = list(attrs["pads"].ints)
    strides = list(attrs.get("strides", helper.make_attribute("strides", [1, 1])).ints)
    dilations = list(attrs.get("dilations", helper.make_attribute("dilations", [1, 1])).ints)
    weight = numpy_helper.to_array(inits[target.input[1]])
    out_shape = shapes.get(target.output[0])
    in_shape = shapes.get(target.input[0])
    if (list(weight.shape[2:]) != [3, 3] or pads != [1, 1, 1, 1] or strides != [1, 1]
            or dilations != [1, 1] or int(attrs.get("group", helper.make_attribute("group", 1)).i) != 1):
        raise RuntimeError("only group-1 stride/dilation-1 3x3 Conv with pads=1 is supported")
    if not in_shape or not out_shape or len(in_shape) != 4 or in_shape[2] != out_shape[2] or out_shape[2] % a.parts:
        raise RuntimeError(f"cannot split shapes {in_shape} -> {out_shape} into {a.parts}")
    rows = out_shape[2] // a.parts
    new_nodes = []
    branch_outputs = []
    prefix = f"/npu_rw/convh_{len(g.node)}"
    for part in range(a.parts):
        out_begin = part * rows
        out_end = out_begin + rows
        begin = max(0, out_begin - 1)
        end = min(in_shape[2], out_end + 1)
        names = {kind: f"{prefix}_{part}_{kind}" for kind in ("starts", "ends", "axes", "input", "weight", "bias", "output")}
        for kind, values_ in (("starts", [begin]), ("ends", [end]), ("axes", [2])):
            g.initializer.append(numpy_helper.from_array(np.array(values_, np.int64), names[kind]))
        new_nodes.append(helper.make_node("Slice", [target.input[0], names["starts"], names["ends"], names["axes"]], [names["input"]], name=f"{prefix}_{part}_slice"))
        for source_index, kind in ((1, "weight"), (2, "bias")):
            if len(target.input) <= source_index or not target.input[source_index]:
                continue
            array = numpy_helper.to_array(inits[target.input[source_index]])
            g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(array), names[kind]))
        conv = onnx.NodeProto()
        conv.CopyFrom(target)
        conv.name = f"{prefix}_{part}_conv"
        conv.input[:] = [names["input"], names["weight"]] + ([names["bias"]] if len(target.input) > 2 and target.input[2] else [])
        conv.output[:] = [names["output"]]
        conv_pads = [0 if part else 1, pads[1], 0 if part < a.parts - 1 else 1, pads[3]]
        for attr in conv.attribute:
            if attr.name == "pads":
                attr.ints[:] = conv_pads
        new_nodes.append(conv)
        branch_outputs.append(names["output"])
    concat = helper.make_node("Concat", branch_outputs, [target.output[0]], axis=2, name=f"{prefix}_concat")
    insert_at = list(g.node).index(target)
    g.node.remove(target)
    for offset, node in enumerate(new_nodes + [concat]):
        g.node.insert(insert_at + offset, node)
    del g.value_info[:]
    onnx.save(model, a.dst)
    print(f"split {a.node} into {a.parts} row ranges; nodes now {len(g.node)}")
    if a.verify:
        from fold_head_transpose import verify
        verify(a.src, a.dst)


if __name__ == "__main__":
    main()
