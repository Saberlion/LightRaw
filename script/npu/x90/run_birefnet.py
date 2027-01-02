"""Deploy and run the compiled BiRefNet X90 chain, then compare its output."""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

NPU_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NPU_ROOT))

from common.device import (
    DEVBIN,
    REPO_ROOT,
    filter_print,
    host_work_path,
    pull,
    push,
    q,
    shell,
    to_wsl_path,
    wsl_python,
)

DEVICE_DIR = "/data/local/tmp/birefnet/chain"
BIREFNET_TMP = REPO_ROOT / "tmp-npu" / "birefnet"
COMPARE_SCRIPT = REPO_ROOT / "scripts" / "npu" / "birefnet" / "compare_tensor_dump.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="3QC0124C03000184", help="device serial")
    parser.add_argument("--iterations", type=int, default=3, help="single-process iteration count")
    parser.add_argument(
        "--single-process",
        action="store_true",
        help="run the whole chain with om_run_birefnet_chain",
    )
    parser.add_argument(
        "--wsl-chain-dir",
        type=Path,
        default=host_work_path("birefnet", "chain"),
        help="host-accessible WSL chain directory",
    )
    parser.add_argument("--runner", type=Path, default=DEVBIN / "om_run_perf")
    parser.add_argument("--chain-runner", type=Path, default=DEVBIN / "om_run_birefnet_chain")
    parser.add_argument("--input-file", type=Path, default=BIREFNET_TMP / "natural1024.f32")
    parser.add_argument("--ref", type=Path, default=BIREFNET_TMP / "x90" / "out_nat_f32.0.bin")
    parser.add_argument("--out-dir", type=Path, default=BIREFNET_TMP / "x90" / "chain")
    return parser.parse_args()


def stage_chain(args: argparse.Namespace, stage: Path) -> list[Path]:
    models = sorted(args.wsl_chain_dir.glob("*.omc"))
    if not models:
        raise FileNotFoundError(f"no .omc models found in {args.wsl_chain_dir}")

    sources = [
        *models,
        args.wsl_chain_dir / "run_chain.sh",
        args.wsl_chain_dir / "chain_plan.txt",
        args.runner,
    ]
    if args.single_process:
        sources.append(args.chain_runner)
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, stage / source.name)

    staged = sorted(path for path in stage.iterdir() if path.is_file())
    print(f"staged {len(staged)} files")
    return staged


def run_chain(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    if args.single_process:
        output = shell(
            args.target,
            f"cd {q(DEVICE_DIR)} && chmod +x om_run_birefnet_chain && "
            f"./om_run_birefnet_chain chain_plan.txt input.bin out_final.bin {args.iterations} "
            "2>&1 | grep -E 'RUN|LOADED|failed'",
        )
        filter_print(output, r"RUN|LOADED|failed")
    else:
        output = shell(
            args.target,
            f"cd {q(DEVICE_DIR)} && chmod +x om_run_perf 2>/dev/null; sh run_chain.sh",
        )
        for line in output.splitlines():
            if line.strip() and "SetPerfMode" not in line:
                print(line)
    print(f"host wall: {int((time.perf_counter() - started) * 1000)} ms")


def compare_output(final: Path, reference: Path) -> None:
    result = wsl_python(
        COMPARE_SCRIPT,
        [to_wsl_path(final), to_wsl_path(reference)],
    )
    for line in (result.stdout or "").splitlines():
        if line.strip() and not re.search(r"localhost|NAT|^w s l", line):
            print(f"compare: {line}")
    if result.returncode != 0:
        raise RuntimeError(f"tensor comparison failed ({result.returncode})")


def main() -> None:
    args = parse_args()
    args.input_file = args.input_file.resolve()
    args.out_dir = args.out_dir.resolve()
    args.ref = args.ref.resolve()

    with tempfile.TemporaryDirectory(prefix="birefnet_chain_stage_") as temp_dir:
        staged = stage_chain(args, Path(temp_dir))
        shell(args.target, f"rm -rf {q(DEVICE_DIR)} && mkdir -p {q(DEVICE_DIR)}", check=True)
        for path in staged:
            push(args.target, path, f"{DEVICE_DIR}/{path.name}")

    input_name = args.input_file.name
    push(args.target, args.input_file, f"{DEVICE_DIR}/{input_name}")
    if input_name != "input.bin":
        shell(
            args.target,
            f"mv {q(f'{DEVICE_DIR}/{input_name}')} {q(f'{DEVICE_DIR}/input.bin')}",
            check=True,
        )

    run_chain(args)

    final = args.out_dir / "out_final.bin"
    final.unlink(missing_ok=True)
    pull(args.target, f"{DEVICE_DIR}/out_final.bin", final)
    print(f"pulled {final}")
    if not final.is_file():
        print("no final output pulled (device run failed?)")
    elif args.ref.is_file():
        compare_output(final, args.ref)
    else:
        print(f"reference not found; skipping comparison: {args.ref}")


if __name__ == "__main__":
    main()
