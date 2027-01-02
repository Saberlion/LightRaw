"""Compare two raw tensor dumps for NPU/CPU golden verification.

usage: compare_outputs.py <actual.bin> <reference.bin> [--dtype f32|f16]
Prints NaN/Inf counts, min/max/mean, cosine similarity, max/mean absolute error.
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("actual")
    ap.add_argument("reference")
    ap.add_argument("--dtype", choices=["f32", "f16"], default="f32")
    args = ap.parse_args()
    dtype = np.float16 if args.dtype == "f16" else np.float32
    actual = np.fromfile(args.actual, dtype=dtype).astype(np.float32)
    reference = np.fromfile(args.reference, dtype=dtype).astype(np.float32)
    if actual.size != reference.size:
        raise SystemExit(f"element count differs: actual={actual.size} reference={reference.size}")
    a = actual.astype(np.float64)
    b = reference.astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    cos = 1.0 if na < 1e-30 and nb < 1e-30 else float(a @ b / (na * nb + 1e-30))
    diff = np.abs(actual - reference)
    for name, value in (("actual", actual), ("reference", reference)):
        print(f"{name}: n={value.size} naninf={int((~np.isfinite(value)).sum())} "
              f"min={float(value.min()):.8g} max={float(value.max()):.8g} mean={float(value.mean()):.8g}")
    print(f"cos={cos:.8f} maxdiff={float(diff.max()):.8g} meanabs={float(diff.mean()):.8g}")


if __name__ == "__main__":
    main()
