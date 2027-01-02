"""Audit host-visible boundary tensors of an om_run_birefnet_hybrid plan.

usage: audit_chain_boundaries.py <plan.txt> [model_dir]
Only reads ONNX metadata (external weights are not loaded). Prints per-model
output bytes, largest producer->consumer edges, and unused model outputs.
model_dir optionally locates ONNX files when they differ from the .om directory.
"""
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
import onnx

plan_path = Path(sys.argv[1])
root = Path(sys.argv[2]) if len(sys.argv) > 2 else plan_path.parent
models = []
for line in plan_path.read_text(encoding="utf-8").splitlines():
    fields = line.split()
    if not fields or not fields[0].endswith(".om"):
        continue
    fields = fields[:1] + [name for field in fields[1:] for name in field.split(",")]
    path = root / (fields[0][:-3] + ".onnx")
    model = onnx.load(str(path), load_external_data=False)
    nout = len(model.graph.output)
    outputs = fields[-nout:]
    inputs = fields[1:-nout]
    if len(inputs) != len(model.graph.input):
        raise RuntimeError(f"{path.name}: plan inputs {len(inputs)} != graph {len(model.graph.input)}")
    # Plans may use numeric buffer aliases rather than ONNX tensor names; counts
    # and output order (not aliases) define the dataflow contract.
    def nbytes(v):
        shape = [d.dim_value for d in v.type.tensor_type.shape.dim]
        dtype = onnx.helper.tensor_dtype_to_np_dtype(v.type.tensor_type.elem_type)
        return int(np.prod(shape)) * np.dtype(dtype).itemsize
    ins = {v.name: nbytes(v) for v in model.graph.input}
    outs = {v.name: nbytes(v) for v in model.graph.output}
    models.append((path.name, inputs, outputs, ins, outs))

edges = defaultdict(int)
producers = {}
# Built-in .deform steps are host producers too, but have no ONNX metadata.
for line in plan_path.read_text(encoding="utf-8").splitlines():
    fields = line.split()
    if fields and fields[0].endswith(".deform"):
        producers[fields[-1]] = fields[0]
for name, inputs, outputs, ins, outs in models:
    print(f"{name}: inputs={sum(ins.values())/1e6:.1f} MB outputs={sum(outs.values())/1e6:.1f} MB")
    for tensor in outputs:
        producers[tensor] = name
    for tensor, size in ins.items():
        edges[tensor] += size
print("\nLargest host-visible edges:")
for tensor, size in sorted(edges.items(), key=lambda kv: kv[1], reverse=True)[:14]:
    print(f"  {size/1e6:7.1f} MB  {producers.get(tensor, '<external>')} -> {tensor}")
print("\nUnused model outputs:")
found = False
for name, inputs, outputs, ins, outs in models:
    for tensor, size in outs.items():
        if tensor not in edges:
            print(f"  {size/1e6:7.1f} MB  {name}: {tensor}")
            found = True
if not found:
    print("  none (apart from final outputs)")
print(f"\nTotal producer output bytes: {sum(sum(o.values()) for _,_,_,_,o in models)/1e6:.1f} MB")
print(f"Total consumer edge bytes: {sum(edges.values())/1e6:.1f} MB")
