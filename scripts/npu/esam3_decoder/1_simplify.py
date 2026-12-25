"""Step 1 for the ESAM3 decoder rebuild: simplify the app's decoder ONNX with
static shapes and report what is left. Output goes to the WSL work dir."""
import collections
import sys
import time

import onnx

sys.setrecursionlimit(200000)
import onnxsim  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
t0 = time.time()
model = onnx.load(src)
before = len(model.graph.node)
kwargs = {}
if "skip_check" in onnxsim.simplify.__code__.co_varnames:
    kwargs["skip_check"] = True
print("simplify kwargs", kwargs, flush=True)
sim, ok = onnxsim.simplify(model, **kwargs)
print("simplified ok=", ok, "nodes", before, "->", len(sim.graph.node), "in %.0fs" % (time.time() - t0), flush=True)
onnx.save(sim, dst)
g = sim.graph
census = collections.Counter(n.op_type for n in g.node)
print("ops", dict(census.most_common()), flush=True)
print("inputs", [i.name for i in g.input], flush=True)
print("outputs", [o.name for o in g.output], flush=True)
