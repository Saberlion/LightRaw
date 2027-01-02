"""Split large-K 2D MatMul into K partial products and sum them.

Targets the slow Mate 80 FFN shape [576,5120]x[5120,1280] (about 17-19 ms ->
about 5.5 ms in a four-way microbenchmark), without splitting fc1, which is slower
when split. Constants are copied per slice; no initializer is shared by the rewrite.
usage: rewrite_matmul_splitk.py <in.onnx> <out.onnx> [--parts 4] [--min-k 4096]
       [--max-n 2048] [--external]
"""
import argparse
import os
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--min-k", type=int, default=4096)
    ap.add_argument("--max-n", type=int, default=2048)
    ap.add_argument("--external", action="store_true")
    args = ap.parse_args()
    m = onnx.load(args.src, load_external_data=not args.external)
    inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
    sh = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
          for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
    for i in m.graph.initializer:
        sh.setdefault(i.name, list(i.dims))
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    def const(name, values):
        g.initializer.append(numpy_helper.from_array(np.asarray(values, np.int64), name))
        return name
    new_nodes = []
    count = 0
    for n in g.node:
        if n.op_type != "MatMul" or len(n.input) < 2 or n.input[1] not in inits:
            new_nodes.append(n)
            continue
        sa, sb = sh.get(n.input[0]), sh.get(n.input[1])
        if not sa or not sb or len(sa) != 2 or len(sb) != 2 or not all(isinstance(d, int) for d in sa + sb):
            new_nodes.append(n)
            continue
        K, N = sa[1], sb[1]
        if K < args.min_k or N > args.max_n or K % args.parts:
            new_nodes.append(n)
            continue
        p = f"sk{count}_"
        weight = inits[n.input[1]]
        if weight.data_location == onnx.TensorProto.EXTERNAL:
            from onnx.external_data_helper import load_external_data_for_tensor
            load_external_data_for_tensor(weight, os.path.dirname(os.path.abspath(args.src)))
        w = numpy_helper.to_array(weight)
        partials = []
        for j in range(args.parts):
            k0, k1 = K * j // args.parts, K * (j + 1) // args.parts
            weight_name = p + f"w{j}"
            g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(w[k0:k1]), weight_name))
            slice_name, mm_name = p + f"a{j}", p + f"mm{j}"
            new_nodes.append(helper.make_node("Slice", [n.input[0],
                const(p + f"b{j}", [k0]), const(p + f"e{j}", [k1]), const(p + f"ax{j}", [1])], [slice_name], name=p + f"slice{j}"))
            new_nodes.append(helper.make_node("MatMul", [slice_name, weight_name], [mm_name], name=p + f"matmul{j}"))
            partials.append(mm_name)
        acc = partials[0]
        for j, part in enumerate(partials[1:]):
            out = n.output[0] if j == args.parts - 2 else p + f"acc{j}"
            new_nodes.append(helper.make_node("Add", [acc, part], [out], name=p + f"add{j}"))
            acc = out
        count += 1
    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    onnx.save(m, args.dst)
    print(f"split {count} MatMul into {args.parts} K-parts; nodes now {len(g.node)}")
if __name__ == "__main__":
    main()
