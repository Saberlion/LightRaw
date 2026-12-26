"""Reference values for an intermediate-tensor probe: runs the model in ORT
with the probed nodes added as outputs and stores one file per node.
usage: probe_ref2.py <model.onnx> <input.bin> <input_shape e.g. 1,3,384,384> <nodes-file> <out-dir>
Writes <out-dir>/ref.<i>.bin in the order of the nodes file."""
import sys

import numpy as np
import onnx
import onnxruntime as ort

model_path, input_bin, shape, nodes_file, out_dir = sys.argv[1:6]
shape = tuple(int(v) for v in shape.split(","))
model = onnx.load(model_path)
nodes = [line.strip() for line in open(nodes_file) if line.strip()]
by_out = {o: n for n in model.graph.node for o in n.output}
existing = {o.name for o in model.graph.output}
for index, node in enumerate(nodes):
    producer = next((n for n in model.graph.node if n.name == node), None)
    if producer is None:
        raise SystemExit("node not found: " + node)
    name = producer.output[0]
    if name not in existing:
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    print(index, node, "->", name)
onnx.save(model, model_path + ".probe.onnx")
ort.set_default_logger_severity(3)
sess = ort.InferenceSession(model_path + ".probe.onnx", providers=["CPUExecutionProvider"])
x = np.fromfile(input_bin, np.float32).reshape(shape)
# Ask for the probed tensors by name in the order of the nodes file: the
# device lists probe outputs in that order too, whereas ORT's default order
# starts with the graph's original output.
wanted = [next(n for n in model.graph.node if n.name == node).output[0] for node in nodes]
outs = sess.run(wanted, {sess.get_inputs()[0].name: x})
for index, value in enumerate(outs):
    value.astype(np.float32).tofile("%s/ref.%d.bin" % (out_dir, index))
print("wrote", len(outs), "references to", out_dir)
