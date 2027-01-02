"""Fold ESAM3 token/head reshapes around a transpose into one explicit 4D view.

Pattern: Reshape[T,H,D] -> Transpose[1,0,2] -> Reshape[1,H,T,D]
Result:  Reshape[1,T,H,D] -> Transpose[0,2,1,3]
The flattened element order and all arithmetic are unchanged. The rewrite removes
one Reshape and exposes the actual 0213 layout to the device compiler directly.

usage: fold_head_transpose.py <in.onnx> <out.onnx> [--verify]
--verify runs both graphs with the same seeded inputs and requires every output
to be bit-identical on CPU ONNX Runtime.
"""
import argparse

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference


def perm(node):
    return list(next((a.ints for a in node.attribute if a.name == "perm"), []))


def verify(src, dst):
    import onnxruntime as ort

    models = [onnx.load(p) for p in (src, dst)]
    sessions = []
    for label, model in zip(("source", "rewritten"), models):
        try:
            sessions.append(ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]))
        except Exception as exc:
            raise RuntimeError(f"cannot create {label} ORT session: {exc}") from exc
    rng = np.random.default_rng(20270102)
    feeds = {}
    elem_types = {v.name: v.type.tensor_type.elem_type for v in models[0].graph.input}
    for inp in sessions[0].get_inputs():
        dtype = onnx.helper.tensor_dtype_to_np_dtype(elem_types[inp.name])
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        if np.issubdtype(dtype, np.floating):
            feeds[inp.name] = (rng.standard_normal(shape) * 0.02).astype(dtype)
        else:
            feeds[inp.name] = np.zeros(shape, dtype=dtype)
    outputs = [s.run(None, feeds) for s in sessions]
    assert len(outputs[0]) == len(outputs[1])
    for i, (expected, actual) in enumerate(zip(outputs[0], outputs[1])):
        if not np.array_equal(expected, actual):
            diff = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
            raise RuntimeError(f"output {i} differs: maxdiff={diff.max()} naninf={np.count_nonzero(~np.isfinite(actual))}")
    print(f"ORT verify: {len(outputs[0])} outputs bit-identical, 0 NaN/Inf in rewritten outputs"
          if all(np.isfinite(x).all() for x in outputs[1]) else
          f"ORT verify: {len(outputs[0])} outputs bit-identical (non-finite values also match)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    model = onnx.load(args.src)
    inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
    g = inferred.graph
    values = list(g.value_info) + list(g.input) + list(g.output)
    shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim] for v in values}
    for init in g.initializer:
        shapes.setdefault(init.name, list(init.dims))
    inits = {i.name: i for i in g.initializer}
    producers = {o: n for n in g.node for o in n.output}
    consumers = {}
    for node in g.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    remove = set()
    graph_outputs = {o.name for o in g.output}
    count = 0
    for trans in list(g.node):
        if trans.op_type != "Transpose" or perm(trans) != [1, 0, 2] or trans.output[0] in graph_outputs:
            continue
        before = producers.get(trans.input[0])
        after = consumers.get(trans.output[0], [])
        if before is None or before.op_type != "Reshape" or len(after) != 1 or after[0].op_type != "Reshape":
            continue
        after = after[0]
        s0, s1, s2 = shapes.get(before.output[0]), shapes.get(trans.output[0]), shapes.get(after.output[0])
        if not s0 or not s1 or not s2 or len(s0) != 3 or len(s1) != 3 or len(s2) != 4:
            continue
        if s1 != [s0[1], s0[0], s0[2]] or s2 != [1] + s1:
            continue
        if before.input[1] not in inits:
            continue
        # The transpose has only this one consumer, so its output can adopt the
        # second Reshape's name without touching any downstream node.
        trans.output[0] = after.output[0]
        shape_name = f"/npu_rw/head4d_shape_{count}"
        g.initializer.append(numpy_helper.from_array(np.array([1] + s0, np.int64), shape_name))
        before.input[1] = shape_name
        for attr in trans.attribute:
            if attr.name == "perm":
                attr.ints[:] = [0, 2, 1, 3]
        after.name = f"/npu_rw/remove_head4d_{count}"
        remove.add(after.name)
        count += 1
    if not count:
        raise RuntimeError("no eligible token/head transpose chains found")
    nodes = [n for n in g.node if n.name not in remove]
    del g.node[:]
    g.node.extend(nodes)
    del g.value_info[:]
    produced = {}
    for node in g.node:
        for output in node.output:
            if output in produced:
                raise RuntimeError(f"duplicate tensor {output}: {produced[output]} and {node.name}")
            produced[output] = node.name
    onnx.save(inferred, args.dst)
    print(f"folded {count} token/head transpose chains; nodes {len(model.graph.node)} -> {len(nodes)}")
    if args.verify:
        verify(args.src, args.dst)


if __name__ == "__main__":
    main()
