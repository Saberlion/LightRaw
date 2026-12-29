"""Extract a node range of an ONNX graph as its own model, with the
range's input tensors taken from a real run of the whole graph (so the layout
context inside the range is the real one).
usage: shake_extract.py <model.onnx> <out dir> <first> <last> <name> [input.f32]
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

src, out, first, last, name = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
os.makedirs(out, exist_ok=True)
m = onnx.load(src)
g = m.graph
ort.set_default_logger_severity(3)
inits = {i.name for i in g.initializer}
nodes = list(g.node)[first:last + 1]
produced = {o for n in nodes for o in n.output}
inputs = []
for n in nodes:
    for i in n.input:
        if i and i not in inits and i not in produced and i not in inputs:
            inputs.append(i)
outputs = [o for o in nodes[-1].output if o]
print("range", first, last, "nodes", len(nodes), "inputs", [i[-40:] for i in inputs], "output", [o[-40:] for o in outputs])

# real values of the boundary tensors from a whole-graph run
shape_in = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
if len(sys.argv) > 6:
    x = np.fromfile(sys.argv[6], np.float32).reshape(shape_in)
else:
    x = np.random.default_rng(7).standard_normal(shape_in).astype(np.float32)
probe = onnx.ModelProto(); probe.CopyFrom(m)
del probe.graph.output[:]
probe.graph.output.extend(onnx.helper.make_tensor_value_info(i, onnx.TensorProto.FLOAT, None) for i in inputs)
feeds = {g.input[0].name: x}
values = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)
for i, v in zip(inputs, values):
    v.astype(np.float32).tofile(os.path.join(out, f"{name}.in{inputs.index(i)}.bin"))
    print("  input", i[-40:], v.shape, "rms %.3f" % float(np.sqrt((v.astype(np.float64) ** 2).mean())))

sub = onnx.helper.make_model(
    onnx.helper.make_graph(
        nodes, name,
        [onnx.helper.make_tensor_value_info(i, onnx.TensorProto.FLOAT, list(values[k].shape)) for k, i in enumerate(inputs)],
        [onnx.helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None) for o in outputs],
        [t for t in g.initializer if any(t.name in n.input for n in nodes)],
    ),
    opset_imports=list(m.opset_import),
)
sub.ir_version = m.ir_version
onnx.save(sub, os.path.join(out, name + ".onnx"))
outs = ort.InferenceSession(os.path.join(out, name + ".onnx"), providers=["CPUExecutionProvider"]).run(
    None, {i: values[k] for k, i in enumerate(inputs)})
for k, v in enumerate(outs):
    v.astype(np.float32).tofile(os.path.join(out, f"{name}.gold{k}.bin"))
    print("  output", outputs[k][-40:], v.shape)
