"""Run the validated single-graph XE90 Shake Reduction model (no HAP)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

NPU_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NPU_ROOT))

from common.device import MODELS, standalone


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="7QB0126509000017", help="device serial")
    parser.add_argument("--runs", type=int, default=1, help="number of timed runs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    standalone(MODELS / "shake_reduction_npu.om", args.target, runs=args.runs)


if __name__ == "__main__":
    main()
