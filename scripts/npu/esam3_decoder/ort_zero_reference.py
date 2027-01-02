"""Run an ONNX stage on CPU ORT with zero inputs and write float32 references.

usage: ort_zero_reference.py <model.onnx> <output_dir>
"""
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

model = onnx.load(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
types = {v.name: v.type.tensor_type.elem_type for v in model.graph.input}
feeds = {}
for inp in session.get_inputs():
    dtype = onnx.helper.tensor_dtype_to_np_dtype(types[inp.name])
    arr = np.zeros([d if isinstance(d, int) else 1 for d in inp.shape], dtype=dtype)
    if inp.name == "exemplar_mask":
        arr.fill(1)
    feeds[inp.name] = arr
for i, value in enumerate(session.run(None, feeds)):
    array = np.asarray(value)
    print(i, array.shape, "naninf", int(np.count_nonzero(~np.isfinite(array))), "min/max/mean", float(array.min()), float(array.max()), float(array.mean()))
    array.astype(np.float32).tofile(out / f"out.{i}.bin")
