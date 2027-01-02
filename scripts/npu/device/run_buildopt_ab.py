"""A/B precision/format build options on one model with zero inputs.

usage: run_buildopt_ab.py <model.om> [--target SERIAL] [--modes default,0,1]
Outputs are pulled per mode and compared to the first (default) mode.
"""
import argparse
import re
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script" / "npu"))
from common.device import DEVBIN, REPO_ROOT, filter_print, mkdir, pull, push, shell, zero_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--target", default="62U0125625000003")
    ap.add_argument("--modes", default="default,0,1")
    a = ap.parse_args()
    dev = "/data/local/tmp/lightraw-npu"
    mkdir(a.target, dev)
    for f in (a.model, DEVBIN / "om_run_optout", DEVBIN / "om_contract"):
        push(a.target, f, f"{dev}/{f.name}")
    shell(a.target, f"cd {dev} && chmod 755 om_run_optout om_contract")
    contract = shell(a.target, f"cd {dev} && ./om_contract {a.model.name} 2>&1")
    sizes = [int(x) for x in re.findall(r"^\s*IN\[\d+\].*bytes=(\d+)", contract, re.M)]
    if not sizes:
        raise RuntimeError(f"no input contract for {a.model.name}")
    inputs = []
    for i, size in enumerate(sizes):
        leaf = f"in{i}.bin"
        zero_file(a.target, f"{dev}/{leaf}", size)
        inputs.append(leaf)
    baseline = None
    for mode in a.modes.split(","):
        if mode == "default":
            env = ""
        elif mode.startswith("tuning"):
            env = f"TUNING_STRATEGY={mode[6:]}"
        elif mode.startswith("cores"):
            env = f"NPU_CORES={mode[5:]}"
        elif mode.startswith("format"):
            env = f"FORMAT_MODE={mode[6:]}"
        else:
            env = f"PRECISION_MODE={mode} FORMAT_MODE={mode}"
        shell(a.target, f"cd {dev} && rm -f out.*.bin")
        cmd = (f"cd {dev}; export LD_LIBRARY_PATH=/system/lib64/platformsdk:/system/lib64/ndk:"
               f"/system/lib64:/vendor/lib64:{dev}; {env} ./om_run_optout {a.model.name} out {' '.join(inputs)} 2>&1")
        output = shell(a.target, cmd)
        print(f"=== {mode}")
        filter_print(output, r"PrecisionMode|FormatMode|attach build|Run =|init=|failed|incomplete")
        listing = shell(a.target, f"cd {dev} && ls out.*.bin 2>/dev/null")
        local = []
        for name in listing.split():
            dest = REPO_ROOT / "tmp-npu" / "standalone_out" / f"{a.model.stem}.{mode}.{name}"
            pull(a.target, f"{dev}/{name}", dest)
            local.append(dest)
        if baseline is None:
            baseline = [np.fromfile(p, np.float32) for p in local]
        else:
            for i, path in enumerate(local):
                value = np.fromfile(path, np.float32)
                ref = baseline[i]
                af = value.astype(np.float64); bf = ref.astype(np.float64)
                print(f"out{i}: naninf={int((~np.isfinite(value)).sum())} cos={float(af @ bf / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30)):.8f} maxdiff={float(np.abs(value-ref).max()):.6f}")


if __name__ == "__main__":
    main()
