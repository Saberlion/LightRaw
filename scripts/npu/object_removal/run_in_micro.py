"""Run the large-L InstanceNorm micro variants on device with the REAL seeded input
and compare to the CPU ORT reference. Demonstrates that the avgpool/ReduceMean
decomposition overflows fp16 on the variance reduction (range blows up, meanabs
~0.67) while native LayerNormalization stays accurate (meanabs ~3e-4).

Prereq: build_in_micro via rewrite_instancenorm.py (IN_MEAN_OP=avgpool2 IN_VAR_OP=avgpool
for in_decomp; IN_OP=layernorm for in_ln) and make_in_micro.py for in.f32/ref.f32.
usage: run_in_micro.py [work_dir]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "script" / "npu"))
from common.device import REPO_ROOT, host_work_path, standalone  # noqa: E402

T = Path(sys.argv[1]) if len(sys.argv) > 1 else host_work_path("osor", "in_micro")
ref = np.fromfile(T / "ref.f32", np.float32)
for name in ("in_decomp", "in_ln"):
    print("===", name, "(real std-1 input)")
    standalone(T / f"{name}.om", "62U0125625000003", inputs=[str(T / "in.f32")], runs=2, pull_out=True)
    out = REPO_ROOT / "tmp-npu" / "standalone_out" / f"{name}.out.0.bin"
    a = np.fromfile(out, np.float32)
    af = a.astype(np.float64)
    bf = ref.astype(np.float64)
    print("naninf", int((~np.isfinite(a)).sum()),
          "cos", float(af @ bf / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30)),
          "maxdiff", float(np.abs(a - ref).max()), "meanabs", float(np.abs(a - ref).mean()),
          "min/max/mean", float(a.min()), float(a.max()), float(a.mean()))
