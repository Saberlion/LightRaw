"""Compare the lean BiRefNet rewrite with the original model on fixed inputs.

Runs both graphs with onnxruntime on every input file given (`float32
1x3x1024x1024`, raw bytes) and reports, per input: NaN/Inf count, min/max/mean
of both outputs, the largest absolute and relative difference of the logits and
of the sigmoid mask in 8-bit levels, and how many pixels differ by more than
one level. Exit status is non-zero when a tolerance is exceeded.

usage: lean_deform_verify.py original.onnx lean.onnx input.f32 [input2.f32 ...]
       [--max-logit 2e-2] [--max-level 1]
"""
import argparse

import numpy as np
import onnxruntime as ort


def stats(array):
    return dict(nan=int(np.isnan(array).sum()), inf=int(np.isinf(array).sum()), min=float(array.min()), max=float(array.max()), mean=float(array.mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("original")
    parser.add_argument("lean")
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--max-logit", type=float, default=2e-2, help="largest tolerated |logit difference|")
    parser.add_argument("--max-level", type=int, default=1, help="largest tolerated sigmoid-mask difference in 8-bit levels")
    args = parser.parse_args()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    original = ort.InferenceSession(args.original, options, providers=["CPUExecutionProvider"])
    lean = ort.InferenceSession(args.lean, options, providers=["CPUExecutionProvider"])
    failed = False
    for path in args.inputs:
        x = np.fromfile(path, dtype=np.float32).reshape(1, 3, 1024, 1024)
        a = original.run(None, {original.get_inputs()[0].name: x})[0]
        b = lean.run(None, {lean.get_inputs()[0].name: x})[0]
        diff = np.abs(a - b)
        scale = max(float(np.abs(a).max()), 1e-6)
        mask_a = (1.0 / (1.0 + np.exp(-a)) * 255.0).round()
        mask_b = (1.0 / (1.0 + np.exp(-b)) * 255.0).round()
        level = np.abs(mask_a - mask_b)
        over = int((level > args.max_level).sum())
        cos = float((a.ravel() @ b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        ok = diff.max() <= args.max_logit and over == 0 and not np.isnan(b).any()
        failed |= not ok
        print(
            "%s\n  original %s\n  lean      %s\n  |dlogit| max %.3e mean %.3e relative %.3e  cos %.8f  mask levels max %d over %d: %s"
            % (
                path.split("/")[-1],
                stats(a),
                stats(b),
                diff.max(),
                diff.mean(),
                diff.max() / scale,
                cos,
                level.max(),
                over,
                "OK" if ok else "FAILED",
            )
        )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
