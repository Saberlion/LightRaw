"""Bypass directly consecutive Reshape nodes when the first has one consumer.

Only tensor views change: the second Reshape consumes the first Reshape's input
and keeps its own target shape and output name. Graph-output boundaries and shared
intermediates are left untouched.

usage: fold_consecutive_reshapes.py <in.onnx> <out.onnx> [--verify]
"""
import argparse

import numpy as np
import onnx
from onnx import shape_inference


def verify(src, dst):
    import onnxruntime as ort
    models = [onnx.load(p) for p in (src, dst)]
    sessions = [ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]) for m in models]
    rng = np.random.default_rng(20270102)
    feeds = {}
    elem_types = {v.name: v.type.tensor_type.elem_type for v in models[0].graph.input}
    for inp in sessions[0].get_inputs():
        dtype = onnx.helper.tensor_dtype_to_np_dtype(elem_types[inp.name])
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        feeds[inp.name] = ((rng.standard_normal(shape) * 0.02).astype(dtype) if np.issubdtype(dtype, np.floating)
                           else np.zeros(shape, dtype=dtype))
    outputs = [s.run(None, feeds) for s in sessions]
    for i, (expected, actual) in enumerate(zip(outputs[0], outputs[1])):
        if not np.array_equal(expected, actual):
            raise RuntimeError(f"output {i} differs: maxdiff={np.abs(expected - actual).max()}")
    print(f"ORT verify: {len(outputs[0])} outputs bit-identical, NaN/Inf={sum(np.count_nonzero(~np.isfinite(x)) for x in outputs[1])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    model = shape_inference.infer_shapes(onnx.load(a.src), check_type=False, strict_mode=False)
    g = model.graph
    producers = {o: n for n in g.node for o in n.output}
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    graph_outputs = {o.name for o in g.output}
    remove = set()
    count = 0
    for second in list(g.node):
        if second.op_type != "Reshape":
            continue
        first = producers.get(second.input[0])
        if first is None or first.op_type != "Reshape" or first.output[0] in graph_outputs:
            continue
        if len(consumers.get(first.output[0], [])) != 1:
            continue
        second.input[0] = first.input[0]
        first.name = f"/npu_rw/remove_consecutive_reshape_{count}"
        remove.add(first.name)
        count += 1
    nodes = [n for n in g.node if n.name not in remove]
    del g.node[:]
    g.node.extend(nodes)
    del g.value_info[:]
    onnx.save(model, a.dst)
    print(f"folded {count} consecutive Reshape nodes; nodes {len(g.node) + count} -> {len(g.node)}")
    if a.verify:
        verify(a.src, a.dst)


if __name__ == "__main__":
    main()
