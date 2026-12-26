"""LaMa for the NPU, step 3: scale the residual network down for fp16 compute.

With a natural image the FFC residual network (the 36 blocks between the input
convolutions and the decoder) produces activations up to 6.5e5: the
`convg2l` 3x3 convolutions have an L1 gain of about 2200 and their inputs reach
a few hundred. The NPU computes in fp16, which stops at 65504, so those
activations saturate and the inpainted pixels get speckles (49 pixels off by
more than 50 on a 0-255 scale in the natural-image test).

Everything in that part of the network is positively homogeneous apart from
its constants, so the whole section can be multiplied by a constant s:

  Conv(x; W, b)  on s*x with W*s, b*s          gives s*Conv(x; W, b)
  BatchNorm      on s*z with mean*s, bias*s,
                gamma*s                       gives s*BatchNorm(z)
  Relu, Pad, Concat, Reshape, Transpose, Slice are homogeneous
  MatMul with a constant matrix is homogeneous

This script gives every tensor of the section scale s (1/32 by default), folds
the scale into the constants (conv weights and biases, batch-norm parameters,
MatMul matrices), and folds 1/s into the first decoder convolution that
consumes the section's output. The result equals the original network.

usage: 3_rescale.py <in.onnx> <out.onnx> [scale]"""
import collections
import sys

import numpy as np
import onnx
from onnx import numpy_helper

src, dst = sys.argv[1], sys.argv[2]
s = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0 / 32
model = onnx.load(src)
nodes = list(model.graph.node)
inits = {i.name: i for i in model.graph.initializer}
by_out = {o: n for n in nodes for o in n.output}
ffc_idx = [i for i, n in enumerate(nodes) if n.name.startswith("ffc_")]
hi = max(ffc_idx)
# the section starts where the two residual streams are created (the 1x1 and
# 3x3 convolutions before the first spectral transform), so that the first
# residual Add sees both of its inputs at the same scale
index = {n.name: i for i, n in enumerate(nodes)}
HOMOGENEOUS = ("Conv", "Relu", "Pad", "Add", "BatchNormalization", "Reshape", "Transpose")
# start where the two residual streams are created: walk back from the first
# spectral transform's input through homogeneous producers
starts, stack = [], [nodes[min(ffc_idx)].input[0]]
while stack:
    t = stack.pop()
    p = by_out.get(t)
    if p is None or p.op_type not in HOMOGENEOUS:
        continue
    # only operations that carry a scale (convolution, add, batch norm) can
    # start the section; Relu/Pad just pass the scale of their input through
    if p.op_type in ("Conv", "Add", "BatchNormalization") and p not in starts:
        starts.append(p)
    stack.extend(i for i in p.input if i)
# ... and follow the streams forward until the decoder's first ConvTranspose
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        if i:
            cons[i].append(n)
region = {n.name for n in starts}
frontier = [o for n in starts for o in n.output]
while frontier:
    for c in cons[frontier.pop()]:
        if c.name in region or c.op_type == "ConvTranspose":
            continue
        region.add(c.name)
        frontier.extend(c.output)
PASS = {"Relu", "Pad", "Concat", "Reshape", "Transpose", "Slice", "Identity", "Squeeze", "Unsqueeze"}
scale = {i.name: 1.0 for i in model.graph.initializer}
scale.update({i.name: 1.0 for i in model.graph.input})
stats = collections.Counter()


def arr(name):
    return numpy_helper.to_array(inits[name]).astype(np.float64).copy() if name in inits else None


def set_init(name, array):
    # keep the tensor's original rank (a scalar stays a scalar: the compiler's
    # Clip check requires min and max to have the same number of dims)
    array = array.astype(np.float32).reshape([int(d) for d in inits[name].dims])
    inits[name].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(array), name))


for idx, n in enumerate(nodes):
    const_inputs = [k for k, i in enumerate(n.input) if i and i in inits]
    act_inputs = [k for k, i in enumerate(n.input) if i and i not in inits]
    sin = [scale.get(n.input[k], 1.0) for k in act_inputs]
    if n.op_type in PASS:
        sout = sin[0] if sin else 1.0
        if any(abs(v - sout) > 1e-12 for v in sin):
            raise SystemExit("%s mixes scales %s" % (n.name, sin))
    elif n.name in region:
        sout = s
    else:
        sout = 1.0
    ratio = sout / (sin[0] if sin else 1.0)
    if n.op_type in ("Conv", "ConvTranspose"):
        w = arr(n.input[1])
        w *= ratio
        set_init(n.input[1], w)
        if len(n.input) > 2:
            b = arr(n.input[2])
            set_init(n.input[2], b * sout)
        stats["conv"] += 1
    elif n.op_type == "BatchNormalization":
        gamma, beta, mean, var = (arr(i) for i in n.input[1:5])
        set_init(n.input[1], gamma * ratio)
        set_init(n.input[2], beta * sout)
        set_init(n.input[3], mean * sin[0])
        set_init(n.input[4], var)
        stats["bn"] += 1
    elif n.op_type == "MatMul" and len(const_inputs) == 1 and len(act_inputs) == 1:
        m = arr(n.input[const_inputs[0]])
        set_init(n.input[const_inputs[0]], m * ratio)
        stats["matmul"] += 1
    elif n.op_type in ("Mul", "Div") and len(const_inputs) == 1 and len(act_inputs) == 1:
        if abs(ratio - 1.0) > 1e-12:
            c = arr(n.input[const_inputs[0]])
            if n.op_type == "Mul":
                set_init(n.input[const_inputs[0]], c * ratio)
            else:
                set_init(n.input[const_inputs[0]], c / ratio)
            stats["muldiv"] += 1
    elif n.op_type in ("Add", "Sub"):
        if len(const_inputs) == 1 and len(act_inputs) == 1:
            # a constant added to a scaled activation (a bias) scales with it
            c = arr(n.input[const_inputs[0]])
            set_init(n.input[const_inputs[0]], c * ratio)
            stats["addconst"] += 1
        elif len(const_inputs) == 0:
            if any(abs(v - sout) > 1e-12 for v in sin):
                raise SystemExit("%s adds tensors of different scale %s (out %s)" % (n.name, sin, sout))
            stats["add"] += 1
    elif n.op_type in PASS:
        stats["pass"] += 1
    else:
        if any(abs(v - 1.0) > 1e-12 for v in sin) or abs(sout - 1.0) > 1e-12:
            raise SystemExit("%s (%s) is not homogeneous but sits at scale %s -> %s" % (n.name, n.op_type, sin, sout))
        stats["untouched"] += 1
    for o in n.output:
        scale[o] = sout

# fold the 1/s of the section output into the consumers that leave the scaled area
for o in model.graph.output:
    if abs(scale[o.name] - 1.0) > 1e-12:
        raise SystemExit("graph output %s is still scaled" % o.name)
onnx.save(model, dst)
print("region: %d nodes, scale %g, adjusted: %s" % (len(region), s, dict(stats)))
