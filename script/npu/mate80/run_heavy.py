#!/usr/bin/env python3
"""Run heavy Mate 80 NPU chains individually or together (no HAP)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mate80.npu_flows import run_decoder, run_shake, run_unet  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chain", choices=["unet", "shake", "decoder", "all"], default="all")
    ap.add_argument("--target", default="62U0125625000003")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--optimized-shake", action="store_true")
    ap.add_argument("--shake-original", action="store_true",
                    help="use the original shake seg5 instead of the default LN-unshared swap")
    args = ap.parse_args()
    if args.chain in ("unet", "all"):
        run_unet(args.target, iters=args.iters)
    if args.chain in ("shake", "all"):
        run_shake(args.target, iters=args.iters, optimized=args.optimized_shake,
                  seg5_lnu=not args.shake_original)
    if args.chain in ("decoder", "all"):
        run_decoder(args.target, iters=args.iters)
    return 0


if __name__ == "__main__":
    sys.exit(main())
