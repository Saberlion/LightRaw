"""Deduplicate heavily duplicated ONNX initializers by exact value.

Keeps one initializer per selected duplicate group and redirects every consumer
to it. This is a semantic no-op; device-specific shared-initializer issues must be
checked on target hardware. Intended for duplicated MatMul-ones reduction tables.
usage: dedup_duplicate_inits.py <in.onnx> <out.onnx> [--min-count 100] [--min-total-mb 1]
"""
import argparse
import hashlib
from collections import defaultdict

import numpy as np
import onnx
from onnx import numpy_helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--min-count", type=int, default=100)
    ap.add_argument("--min-total-mb", type=float, default=1.0)
    a = ap.parse_args()
    model = onnx.load(a.src)
    g = model.graph
    groups = defaultdict(list)
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        key = (str(arr.dtype), arr.shape, hashlib.md5(arr.tobytes()).hexdigest())
        groups[key].append(init.name)
    selected = {key: names for key, names in groups.items()
                if len(names) >= a.min_count and names and
                int(np.prod(key[1])) * np.dtype(key[0]).itemsize * len(names) >= a.min_total_mb * 1e6}
    if not selected:
        raise RuntimeError("no duplicate initializer group meets thresholds")
    replace = {}
    saved = 0
    for (dtype, shape, _), names in selected.items():
        keeper = names[0]
        for name in names[1:]:
            replace[name] = keeper
        saved += int(np.prod(shape)) * np.dtype(dtype).itemsize * (len(names) - 1)
    keep = []
    for init in g.initializer:
        if init.name not in replace:
            keep.append(init)
    for node in g.node:
        node.input[:] = [replace.get(name, name) for name in node.input]
    del g.initializer[:]
    g.initializer.extend(keep)
    del g.value_info[:]
    onnx.save(model, a.dst)
    print(f"deduplicated {len(selected)} groups, replaced {len(replace)} initializers, saved {saved/1e6:.1f} MB; inputs={len(g.input)}")


if __name__ == "__main__":
    main()
