"""Write the GroupNorm affine of the SDXL VAE as a 1x1 convolution instead of
per-channel Mul + Add.

The export writes GroupNorm (32 groups) as
    x [1,C,H,W] -> Reshape [1,32,C/32*H*W] -> InstanceNormalization -> Reshape [1,C,H,W]
                -> Mul(weight [C,1,1]) -> Add(bias [C,1,1])
On X90, OMG's `instancenorm_mul_add_pass` mis-fuses that chain (cos 0.43), so the
shipped models insert a x1 scalar Mul after the normalization to break the
pattern; it costs 258 ms (encoder) and 511 ms (decoder) per run.  The affine is a
per-channel linear map, i.e. a 1x1 convolution with a diagonal kernel:

    Conv(IN_out, weight = diag(weight) [C,C,1,1], bias) == Add(Mul(IN_out, weight), bias)

exactly (each output channel reads one input channel).  The compiler has no
InstanceNormalization+Conv fusion, so nothing is mis-fused and no extra pass is
needed; the convolution costs little NPU time (<= 9.7 GFLOP for the largest
block).  Blocks that cannot be rewritten keep the x1 scalar guard.

usage: osor_groupnorm_affine_conv.py <src.onnx> <dst.onnx>
"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1:3]
model = onnx.load(src)
g = model.graph
inits = {i.name: i for i in g.initializer}
consumers = collections.defaultdict(list)
for n in g.node:
    for x in n.input:
        consumers[x].append(n)


def init(name):
    return numpy_helper.to_array(inits[name]) if name in inits else None


new_nodes = []
rewritten = guarded = 0
replaced = set()
for n in g.node:
    if n.name in replaced:
        continue
    if n.op_type != "InstanceNormalization":
        new_nodes.append(n)
        continue
    reshapes = [c for c in consumers[n.output[0]] if c.op_type == "Reshape"]
    muls = [c for r in reshapes for c in consumers[r.output[0]] if c.op_type == "Mul"]
    mul = muls[0] if len(reshapes) == 1 and len(consumers[n.output[0]]) == 1 and len(muls) == 1 and len(consumers[reshapes[0].output[0]]) == 1 else None
    weight = bias = None
    adds = []
    if mul is not None:
        weight_name = mul.input[1] if mul.input[0] == reshapes[0].output[0] else mul.input[0]
        weight = init(weight_name)
        adds = [c for c in consumers[mul.output[0]] if c.op_type == "Add"]
    reshape = reshapes[0] if reshapes else None
    if mul is not None and len(adds) == 1 and len(consumers[mul.output[0]]) == 1 and weight is not None \
            and weight.ndim == 3 and weight.shape[1:] == (1, 1) and init(reshape.input[1]) is not None \
            and init(reshape.input[1]).size == 4:
        add = adds[0]
        bias = init(next(x for x in add.input if x != mul.output[0]))
    else:
        add = bias = None
    if bias is None or bias.reshape(-1).size != weight.reshape(-1).size:
        # Not rewritable (or not the pattern): keep the node and guard it with x1.
        new_nodes.append(n)
        out = n.output[0] + "_x90b"
        new_nodes.append(helper.make_node("Mul", [n.output[0], "groupnorm_conv_guard_one"], [out], name="x90_break_" + n.name))
        guarded += 1
        continue
    channels = int(weight.shape[0])
    diag = np.zeros((channels, channels, 1, 1), np.float32)
    diag[np.arange(channels), np.arange(channels), 0, 0] = weight.reshape(-1)
    w_name, b_name = n.output[0] + "_affine_w", n.output[0] + "_affine_b"
    g.initializer.append(numpy_helper.from_array(diag, w_name))
    g.initializer.append(numpy_helper.from_array(bias.reshape(channels).astype(np.float32), b_name))
    new_nodes.append(n)
    new_nodes.append(reshape)
    # The Conv takes the Add's output name, so consumers need no relinking.
    new_nodes.append(helper.make_node("Conv", [reshape.output[0], w_name, b_name], [add.output[0]],
                                      kernel_shape=[1, 1], name=add.name + "_affine_conv"))
    replaced.update({reshape.name, mul.name, add.name})
    rewritten += 1

g.initializer.append(numpy_helper.from_array(np.array(1.0, np.float32), "groupnorm_conv_guard_one"))
remap = {gn.input[0]: gn.output[0] for gn in new_nodes if gn.name.startswith("x90_break_")}
for n in new_nodes:
    if n.name.startswith("x90_break_"):
        continue
    for i, x in enumerate(n.input):
        if x in remap:
            n.input[i] = remap[x]
del g.node[:]
g.node.extend(new_nodes)
onnx.checker.check_model(model)
onnx.save(model, dst)
print(f"replaced {rewritten} GroupNorm Mul+Add pairs with 1x1 convolutions, kept {guarded} x1 guards")
