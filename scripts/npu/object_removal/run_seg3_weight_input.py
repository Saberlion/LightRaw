"""Run the seg3 runtime-weight-input variant with explicit input bindings.

usage: run_seg3_weight_input.py [dec_segs_dir]
"""
from pathlib import Path
import sys

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script" / "npu"))
from common.device import REPO_ROOT, standalone  # noqa: E402

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/w/cann92/work/osor/dec_segs")
m = onnx.load(str(D / "osor_dec_seg3_wi.onnx"), load_external_data=False)
original = m.graph.input[0]
dtype = onnx.helper.tensor_dtype_to_np_dtype(original.type.tensor_type.elem_type)
shape = [d.dim_value for d in original.type.tensor_type.shape.dim]
zero = D / "original_input_zero.bin"
np.zeros(shape, dtype=dtype).tofile(zero)
inputs = [str(zero)] + [str(D / f"osor_dec_seg3_wi.onnx.{i}.bin") for i in range(len(m.graph.input) - 1)]
print("binding", [v.name for v in m.graph.input])
standalone(D / "osor_dec_seg3_wi.om", "62U0125625000003", inputs=inputs, runs=1, pull_out=True)
out = REPO_ROOT / "tmp-npu" / "standalone_out" / "osor_dec_seg3_wi.out.0.bin"
if out.exists():
    ref_path = REPO_ROOT / "tmp-npu" / "standalone_out" / "integ_dec_out.bin"
    a = np.fromfile(out, np.float32)
    print("output naninf", int((~np.isfinite(a)).sum()), "min/max/mean", float(a.min()), float(a.max()), float(a.mean()))
    if ref_path.exists():
        ref = np.fromfile(ref_path, np.float32)
        af = a.astype(np.float64); bf = ref.astype(np.float64)
        print("vs CPU ORT cos", float(af @ bf / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30)),
              "maxdiff", float(np.abs(a - ref).max()), "meanabs", float(np.abs(a - ref).mean()))
