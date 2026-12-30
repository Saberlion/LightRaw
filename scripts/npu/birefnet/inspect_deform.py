"""Print the deformable-sampling subgraph of one `atrous_conv` scope as ONNX sees it.

usage: inspect_deform.py model.onnx [scope_substring]
"""
import sys

import onnx

model = onnx.load(sys.argv[1])
graph = model.graph
scope = sys.argv[2] if len(sys.argv) > 2 else "decoder_block1/dec_att/aspp_deforms.2/atrous_conv/"
inits = {t.name: t for t in graph.initializer}


def dims(name):
    t = inits.get(name)
    return list(t.dims) if t else None


def short(name):
    return name.split(scope)[-1]


count = 0
for node in graph.node:
    if scope not in node.name:
        continue
    count += 1
    attrs = []
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INTS:
            attrs.append("%s=%s" % (a.name, list(a.ints)))
        elif a.type == onnx.AttributeProto.INT:
            attrs.append("%s=%d" % (a.name, a.i))
        elif a.type == onnx.AttributeProto.FLOAT:
            attrs.append("%s=%g" % (a.name, a.f))
        elif a.type == onnx.AttributeProto.STRING:
            attrs.append("%s=%s" % (a.name, a.s.decode()))
        elif a.type == onnx.AttributeProto.TENSOR:
            attrs.append("%s=<tensor %s>" % (a.name, list(a.t.dims)))
        else:
            attrs.append("%s=<type %d>" % (a.name, a.type))
    ins = []
    for name in node.input:
        d = dims(name)
        ins.append("%s%s" % (short(name), " init%s" % d if d else ""))
    outs = [short(name) for name in node.output]
    print("%-18s %-14s (%s) -> %s  %s" % (short(node.name), node.op_type, ", ".join(ins), ", ".join(outs), " ".join(attrs)))
print("nodes:", count)
