#!/usr/bin/env python3
"""Build heavy Mate 80 NPU models in WSL (Windows) or natively (Linux)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.device import REPO_ROOT, to_wsl_path, wsl  # noqa: E402


def main() -> int:
    # WSL/CANN logs may contain non-GBK characters on Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["unet", "shake", "seg3", "all"], default="all")
    ap.add_argument("--skip-shake-opt", action="store_true")
    args = ap.parse_args()
    steps = []
    if args.model in ("unet", "all"):
        steps.append(["env", "COMPILE=1", "bash", to_wsl_path(REPO_ROOT / "scripts" / "npu" / "object_removal" / "build_unet_npu.sh")])
    if args.model in ("shake", "all"):
        steps.append(["bash", to_wsl_path(REPO_ROOT / "scripts" / "npu" / "shake_xe90" / "build_mate80.sh")])
        if not args.skip_shake_opt:
            steps.append(["bash", to_wsl_path(REPO_ROOT / "scripts" / "npu" / "shake_xe90" / "build_mate80_opt.sh")])
    if args.model in ("seg3", "all"):
        steps.append(["bash", to_wsl_path(REPO_ROOT / "scripts" / "npu" / "object_removal" / "build_seg3_mate80.sh")])
    for command in steps:
        result = wsl(command)
        sys.stdout.write(result.stdout or "")
        if result.returncode != 0:
            print(f"build failed ({result.returncode}): {command}", file=sys.stderr)
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
