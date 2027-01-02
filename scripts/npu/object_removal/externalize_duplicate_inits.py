"""Externalize heavily duplicated initializers as one runtime graph input per group.

Each selected duplicate group becomes a single graph input (rather than thousands
of inline copies). Also writes the original array to <dst>.<index>.bin so a runner
can bind it explicitly. This tests whether runtime inputs reduce device compile
workspace where inline constant deduplication does not help.
usage: externalize_duplicate_inits.py <in.onnx> <out.onnx> [--min-count 100] [--min-total-mb 1]
"""
import argparse
import hashlib
from collections import defaultdict

import numpy as np
import onnx
from onnx import helper, numpy_helper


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
    selected = [(key, names) for key, names in groups.items()
                if len(names) >= a.min_count and
                int(np.prod(key[1])) * np.dtype(key[0]).itemsize * len(names) >= a.min_total_mb * 1e6]
    if not selected:
        raise RuntimeError("no duplicate initializer group meets thresholds")
    inits = {i.name: i for i in g.initializer}
    for index, ((dtype, shape, _), names) in enumerate(selected):
        keeper = names[0]
        arr = numpy_helper.to_array(inits[keeper])
        arr.tofile(f"{a.dst}.{index}.bin")
        g.input.append(helper.make_tensor_value_info(keeper, inits[keeper].data_type, list(shape)))
        for name in names[1:]:
            del inits[name]
        print(f"externalized {len(names)} copies as input {keeper}, array {arr.nbytes/1e6:.2f} MB")
    for node in g.node:
        node.input[:] = [names[0] if name in names else name for name in node.input]
    del g.initializer[:]
    g.initializer.extend(inits.values())
    del g.value_info[:]
    onnx.save(model, a.dst)
    print(f"externalized {len(selected)} groups; runtime inputs now {len(g.input)}")


if __name__ == "__main__":
    main()
