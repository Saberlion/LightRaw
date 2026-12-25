"""Split every shared initializer of an ONNX model into one copy per use site.

Why: the OMG weight-rearrange pass mishandles an initializer that several
operators consume and the compiled model then computes garbage on the device
(ESAM3 decoder transformer, 2026-12-26: pred_boxes cos 0.54 before, 0.999997
after; same class of bug as BiRefNet Round 80). The symptom is
context-dependent - a pruned graph that exposes an intermediate tensor as
output runs correctly, the complete graph does not - so it looks like a
fusion problem in `--out_nodes` probes. Duplicating the initializers makes the
device-side copy pass a no-op and the compile is correct.

usage: 6_unshare_inits.py <src.onnx> <dst.onnx>
"""
import collections
import sys

import onnx
from onnx import numpy_helper


def main(src, dst):
    m = onnx.load(src)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    cnt = collections.Counter()
    for n in g.node:
        for i in n.input:
            cnt[i] += 1
    new_inits = []
    extra = 0
    for ni, n in enumerate(g.node):
        for j, name in enumerate(n.input):
            if name in inits and cnt[name] > 1:
                unique = "%s__u%d_%d" % (name, ni, j)
                new_inits.append(numpy_helper.from_array(numpy_helper.to_array(inits[name]), unique))
                n.input[j] = unique
                extra += 1
    g.initializer.extend(new_inits)
    onnx.save(m, dst)
    print("unshared %d initializer uses (%d copies added, %d total)" % (extra, len(new_inits), len(g.initializer)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
