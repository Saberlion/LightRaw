"""Extract the ancestor subgraph producing one named tensor as a standalone ONNX.
Keeps every original graph input; unused inputs are harmless for OMG probes.
usage: extract_tensor_model.py <in.onnx> <out.onnx> <tensor_name>
"""
import sys
import onnx

src, dst, target = sys.argv[1], sys.argv[2], sys.argv[3]
m = onnx.load(src, load_external_data=False)
inputs = [i.name for i in m.graph.input]
onnx.utils.extract_model(src, dst, inputs, [target])
print(f"extracted {target}: inputs={inputs} -> {dst}")
