"""A/B HIAI device-memory reuse plans without changing production defaults.

Usage: python probe_memory_reuse.py MODEL.om [MODEL2.om ...] [--target SERIAL]
Each model is run with default, LOW, HIGH, LOW, default settings. All outputs are
compared byte-for-byte with the first default run on the device. This is a diagnostic
for om_run_optout's inferred, undocumented HCL API, not a production entrypoint.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "script" / "npu"))
from common.device import DEVBIN, SYSTEM_LIBS, filter_print, mkdir, push, shell  # noqa: E402


def probe(model: Path, target: str) -> None:
    if not model.is_file():
        raise FileNotFoundError(model)
    dev = f"/data/local/tmp/lightraw-reuse-{model.stem}"
    mkdir(target, dev)
    for file in (model, DEVBIN / "om_run_optout", DEVBIN / "om_contract"):
        push(target, file, f"{dev}/{file.name}")
    shell(target, f"cd {dev} && chmod 755 om_run_optout om_contract")
    contract = shell(target, f"cd {dev} && ./om_contract {model.name} 2>&1")
    sizes = [int(x) for x in re.findall(r"^\s*IN\[\d+\].*bytes=(\d+)", contract, re.M)]
    if not sizes:
        raise RuntimeError(f"cannot read input contract for {model}: {contract[-2000:]}")
    inputs = []
    for i, size in enumerate(sizes):
        leaf = f"in{i}.bin"
        shell(target, f"dd if=/dev/zero of={dev}/{leaf} bs={size} count=1 2>/dev/null")
        inputs.append(leaf)
    print(f"=== {model.name}: {len(sizes)} inputs")
    for run_index, (label, plan) in enumerate((("default", 0), ("LOW", 1), ("HIGH", 2), ("LOW-repeat", 1), ("default-repeat", 0))):
        outdir = f"run{run_index}_{label}"
        command = (
            f"cd {dev}; export LD_LIBRARY_PATH={SYSTEM_LIBS}:{dev}; "
            f"rm -f out.*.bin; mkdir -p {outdir}; rm -f {outdir}/out.*.bin; "
            f"REUSE_PLAN={plan} ./om_run_optout {model.name} out {' '.join(inputs)} 2>&1; "
            f"rc=$?; mv out.*.bin {outdir}/ 2>/dev/null; exit $rc"
        )
        output = shell(target, command)
        print(f"--- {label} (REUSE_PLAN={plan})")
        filter_print(output, r"ReusePlan|init=|Run =|failed|absent|incomplete")
        if "Run = 0" not in output:
            raise RuntimeError(f"{model.name} {label} failed")
        if run_index:
            comparison = shell(
                target,
                f"cd {dev}; bad=0; for f in run0_default/out.*.bin; do n=${{f##*/}}; "
                f"cmp -s \"$f\" \"{outdir}/$n\" || {{ echo \"DIFF $n\"; bad=1; }}; done; "
                f"if [ $bad -eq 0 ]; then echo 'all outputs byte-identical to default'; fi",
            )
            print(comparison.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--target", default="62U0125625000003")
    args = parser.parse_args()
    for model in args.models:
        probe(model, args.target)


if __name__ == "__main__":
    main()
