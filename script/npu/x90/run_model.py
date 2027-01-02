"""Run one adapted .om/.omc model on a Kirin X90 device (no HAP)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

NPU_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NPU_ROOT))

from common.device import standalone


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="path to the .om/.omc model")
    parser.add_argument("--target", default="3QC0124C03000184", help="device serial")
    parser.add_argument("--runs", type=int, default=2, help="number of timed runs")
    parser.add_argument("--pull-out", action="store_true", help="pull output tensors")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    standalone(
        args.model.resolve(),
        args.target,
        runs=args.runs,
        pull_out=args.pull_out,
    )


if __name__ == "__main__":
    main()
