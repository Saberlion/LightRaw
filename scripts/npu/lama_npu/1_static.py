"""LaMa for the NPU, step 1: a static 768x768 fp32 copy of the stock export.

The app's CPU model (`lama_fp16.onnx`, opset 18) has dynamic H/W inputs and
fp16 weights, and casts the inputs and a few small coordinate chains to fp16.
The NPU compilers need static shapes, do not take `Shape` nodes with start/end
attributes or `Reshape` nodes with an explicit allowzero, and take fp32
weights. This script
  * fixes both inputs to [1, 3, 768, 768] and [1, 1, 768, 768],
  * converts fp16 weights to fp32 and removes every fp16 cast, so fp32 flows
    everywhere (casts that turn integer tensors into float stay),
  * folds every `Shape` node into a constant (all shapes are static now),
  * simplifies the result with onnxsim.

usage: 1_static.py <lama_fp16.onnx> <out.onnx>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper, shape_inference

sys.setrecursionlimit(200000)
import onnxsim  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
model = onnx.load(src)
graph = model.graph
dims = {"image": [1, 3, 768, 768], "mask": [1, 1, 768, 768]}
for value in list(graph.input) + list(graph.value_info):
    if value.name in dims:
        shape = value.type.tensor_type.shape
        del shape.dim[:]
        for d in dims[value.name]:
            shape.dim.add().dim_value = d
        value.type.tensor_type.elem_type = TensorProto.FLOAT

converted = 0
for init in graph.initializer:
    if init.data_type == TensorProto.FLOAT16:
        array = numpy_helper.to_array(init).astype(np.float32)
        init.CopyFrom(numpy_helper.from_array(array, init.name))
        converted += 1


def cast_to(node):
    return next((a.i for a in node.attribute if a.name == "to"), None) if node.op_type == "Cast" else None


def bypass(nodes, should_bypass):
    """Remove the nodes selected by `should_bypass`, wiring their consumers to their input."""
    rename, keep = {}, []
    for node in nodes:
        if should_bypass(node):
            rename[node.output[0]] = node.input[0]
        else:
            keep.append(node)

    def resolve(name):
        while name in rename:
            name = rename[name]
        return name

    for node in keep:
        for k, name in enumerate(node.input):
            node.input[k] = resolve(name)
    for value in graph.output:
        value.name = resolve(value.name)
    return keep


# every fp16 cast becomes an fp32 cast, so fp32 flows through the small
# coordinate chains too while integer tensors are still converted
for node in graph.node:
    if cast_to(node) == TensorProto.FLOAT16:
        for attribute in node.attribute:
            if attribute.name == "to":
                attribute.i = TensorProto.FLOAT
nodes = list(graph.node)
del graph.value_info[:]
typed = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
elem = {v.name: v.type.tensor_type.elem_type for v in list(typed.graph.value_info) + list(typed.graph.input) + list(typed.graph.output)}
for init in graph.initializer:
    elem.setdefault(init.name, init.data_type)
# a cast to float whose input is already fp32 is a no-op
nodes = bypass(nodes, lambda n: cast_to(n) == TensorProto.FLOAT and elem.get(n.input[0]) == TensorProto.FLOAT)

# Shape nodes -> constants (all shapes are static now)
graph.ClearField("node")
graph.node.extend(nodes)
del graph.value_info[:]
inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
          for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
for init in graph.initializer:
    shapes.setdefault(init.name, list(init.dims))
new_inits, final = [], []
folded = 0
for node in nodes:
    if node.op_type != "Shape":
        final.append(node)
        continue
    shape = shapes.get(node.input[0])
    if shape is None:
        raise SystemExit("Shape of %s is unknown" % node.input[0])
    attrs = {a.name: a.i for a in node.attribute}
    part = shape[attrs.get("start", 0):attrs.get("end", len(shape))]
    new_inits.append(numpy_helper.from_array(np.array(part, np.int64), node.output[0]))
    folded += 1
graph.ClearField("node")
graph.node.extend(final)
graph.initializer.extend(new_inits)

# the export is not topologically sorted; onnxsim requires it
order, produced = [], {i.name for i in graph.initializer} | {i.name for i in graph.input}
pending = list(graph.node)
while pending:
    rest = []
    for node in pending:
        if all(i == "" or i in produced for i in node.input):
            order.append(node)
            produced.update(node.output)
        else:
            rest.append(node)
    if len(rest) == len(pending):
        raise SystemExit("cycle or missing producer at: " + ", ".join(n.name for n in rest[:3]))
    pending = rest
graph.ClearField("node")
graph.node.extend(order)

model, ok = onnxsim.simplify(model)
# the compiler's ONNX front end only accepts Reshape without an explicit allowzero
for node in model.graph.node:
    if node.op_type == "Reshape":
        keep_attr = [a for a in node.attribute if a.name != "allowzero"]
        del node.attribute[:]
        node.attribute.extend(keep_attr)
onnx.save(model, dst)

import onnxruntime as ort  # noqa: E402
import numpy as np  # noqa: E402,F811
ort.set_default_logger_severity(3)
rng = np.random.default_rng(0)
image = rng.uniform(0, 1, (1, 3, 768, 768)).astype(np.float32)
mask = (rng.uniform(0, 1, (1, 1, 768, 768)) > 0.5).astype(np.float32)
ref = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {"image": image, "mask": mask})[0].astype(np.float64).ravel()
new = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"image": image, "mask": mask})[0].astype(np.float64).ravel()
print("fp16 weights converted:", converted, "Shape folded:", folded, "simplify ok=", ok, "nodes:", len(model.graph.node))
print("vs stock model: cos %.6f maxdiff %.5f" % (float(ref @ new / (np.linalg.norm(ref) * np.linalg.norm(new))), float(np.abs(ref - new).max())))
kinds = {}
for node in model.graph.node:
    kinds[node.op_type] = kinds.get(node.op_type, 0) + 1
print("ops:", dict(sorted(kinds.items(), key=lambda kv: -kv[1])[:16]))
