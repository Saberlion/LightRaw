"""Compare an original ONNX model with a rewritten one on fixed inputs.

usage: lean_verify.py original.onnx rewritten.onnx input.bin dtype shape
       [--max-abs 1e-4] [--max-rel 1e-5]
dtype: f32 | u8;  shape: comma-separated dims of the single input.
Reports NaN/Inf counts, min/max/mean of both outputs, the largest absolute and
relative difference and the cosine of the flattened outputs. Exit status is
non-zero when a tolerance is exceeded.
"""
import argparse

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("original")
    parser.add_argument("rewritten")
    parser.add_argument("input")
    parser.add_argument("dtype", choices=["f32", "u8"])
    parser.add_argument("shape")
    parser.add_argument("--max-abs", type=float, default=1e-4)
    parser.add_argument("--max-rel", type=float, default=1e-5)
    args = parser.parse_args()

    shape = [int(d) for d in args.shape.split(",")]
    x = np.fromfile(args.input, dtype=np.uint8 if args.dtype == "u8" else np.float32)
    count = int(np.prod(shape))
    if x.size < count:
        raise SystemExit("input holds %d elements, the shape needs %d" % (x.size, count))
    x = x[:count].reshape(shape)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    runs = []
    for path in (args.original, args.rewritten):
        session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        out = session.run(None, {session.get_inputs()[0].name: x})[0].astype(np.float64)
        runs.append(out)
        print(
            "%s: nan %d inf %d min %.6f max %.6f mean %.6f"
            % (path.split("/")[-1], np.isnan(out).sum(), np.isinf(out).sum(), out.min(), out.max(), out.mean())
        )
    a, b = runs
    diff = np.abs(a - b)
    scale = max(float(np.abs(a).max()), 1e-12)
    cos = float((a.ravel() @ b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    ok = diff.max() <= args.max_abs and diff.max() / scale <= args.max_rel and not np.isnan(b).any()
    print(
        "|diff| max %.3e mean %.3e relative %.3e cos %.10f: %s"
        % (diff.max(), diff.mean(), diff.max() / scale, cos, "OK" if ok else "FAILED")
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
