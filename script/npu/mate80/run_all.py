#!/usr/bin/env python3
"""Run the verified Mate 80 standalone NPU suite via executables (no HAP)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.device import MODELS, REPO_ROOT, standalone  # noqa: E402
from mate80.npu_flows import (  # noqa: E402
    run_birefnet, run_decoder, run_esam3, run_sam, run_shake, run_unet,
)

SINGLE = [
    "nind_v2.om", "lama_m80.om", "2xBHI_small_span_rapidraw.om",
    "depth_anything_v2_vits.om", "depth_anything_3_mono_large_q8.om",
    "efficientsam3_ev_m_image_encoder.om", "efficientsam3_ev_m_text_encoder.om",
    "clip_vision_om.om", "clip_text_mi2.om", "mediapipe_selfie_multiclass.om",
    "mediapipe_face_landmarks.om",
]
EXTRA = [
    REPO_ROOT / "npu-models" / "om" / "poc" / "u2net.om",
    REPO_ROOT / "npu-models" / "om" / "kirinx90" / "sam_vit_b_decoder.om",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default="62U0125625000003")
    ap.add_argument("--skip-chains", action="store_true")
    ap.add_argument("--include-heavy", action="store_true")
    args = ap.parse_args()
    results = []
    for model in [MODELS / name for name in SINGLE] + EXTRA:
        ms = standalone(model, args.target, runs=2)
        results.append((model.name, ms))
        print(f"{model.name:46s} {ms if ms is not None else 'FAIL'}")
    if not args.skip_chains:
        print("\n=== chains ===")
        run_sam(args.target)
        run_esam3(args.target)
        run_birefnet(args.target)
        if args.include_heavy:
            print("=== heavy NPU chains ===")
            run_decoder(args.target)
            run_shake(args.target)
            run_unet(args.target)
    print("\n=== summary ===")
    for name, ms in results:
        print(f"{name:46s} {ms if ms is not None else 'FAIL'}")
    return 1 if any(ms is None for _, ms in results) else 0


if __name__ == "__main__":
    sys.exit(main())
