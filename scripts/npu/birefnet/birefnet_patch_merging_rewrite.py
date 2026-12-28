"""Rewrite BiRefNet's Patch Merging blocks as identity 2x2 stride-2 convolutions.

The exported graph extracts four spatial phases (y even/odd, x even/odd) with six Slice
nodes and concatenates them on the channel axis.  An identity Conv with one output channel
per (phase, input channel) computes exactly the same NHWC tensor:

    x NHWC -> Transpose(0,3,1,2) -> identity Conv(2x2,stride=2) -> Transpose(0,2,3,1)

The weights are built in the original Concat input order, so downstream LayerNorm and
reduction weights keep their meaning.  No arithmetic changes or approximation is involved.

usage: birefnet_patch_merging_rewrite.py <src.onnx> <dst.onnx> [--check <input.f32>]
"""
import argparse
import collections

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--check", help="optional f32 input file for an ORT equivalence check")
    args = ap.parse_args()

    model = onnx.load(args.src)
    inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
    g = inferred.graph
    shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None
                       for d in v.type.tensor_type.shape.dim]
              for v in list(g.value_info) + list(g.input) + list(g.output)}
    initializers = {i.name: i for i in g.initializer}
    producers = {o: n for n in g.node for o in n.output}
    consumers = collections.defaultdict(list)
    for n in g.node:
        for x in n.input:
            consumers[x].append(n)

    def scalar(n, name):
        if name not in initializers:
            return None
        a = numpy_helper.to_array(initializers[name])
        return int(a.reshape(-1)[0])

    def phase_of_slice(n):
        """Return (base_input, (dy,dx)) for a Slice chain, or None."""
        if n.op_type != "Slice":
            return None
        # The second Slice is on axis 2 (x); its input is the first Slice on axis 1 (y).
        axes = [scalar(n, name) for name in n.input[3:4]]
        if axes != [2]:
            return None
        step = scalar(n, n.input[4]) if len(n.input) > 4 else None
        if step != 2:
            return None
        first = producers.get(n.input[0])
        if first is None or first.op_type != "Slice":
            return None
        axes0 = [scalar(first, name) for name in first.input[3:4]]
        step0 = scalar(first, first.input[4]) if len(first.input) > 4 else None
        if axes0 != [1] or step0 != 2:
            return None
        dy = scalar(first, first.input[1]) if len(first.input) > 1 else 0
        dx = scalar(n, n.input[1]) if len(n.input) > 1 else 0
        return first.input[0], (dy, dx)

    replacements = []
    for n in g.node:
        if n.op_type != "Concat" or len(n.input) != 4 or "/downsample" not in n.name:
            continue
        axis = next((a.i for a in n.attribute if a.name == "axis"), None)
        if axis not in (-1, 3):
            continue
        base = None
        phases = []
        for x in n.input:
            p = phase_of_slice(producers.get(x))
            if p is None:
                break
            if base is None:
                base = p[0]
            elif base != p[0]:
                break
            phases.append(p[1])
        if len(phases) != 4 or base is None:
            continue
        old_nodes = {n.name}
        for x in n.input:
            second = producers[x]
            old_nodes.add(second.name)
            old_nodes.add(producers[second.input[0]].name)
        # Only remove the old chain if no other node consumes its intermediates.
        if any(c.name not in old_nodes for x in n.input for c in consumers[x]):
            continue
        if any(c.name not in old_nodes for x in n.input for c in consumers[producers[x].input[0]]):
            continue
        shape = shapes.get(n.output[0])
        if not shape or len(shape) != 4 or any(not isinstance(v, int) or v <= 0 for v in shape):
            continue
        replacements.append((n, base, phases, shape, old_nodes))

    if not replacements:
        raise RuntimeError("no Patch Merging blocks matched")

    new_nodes = []
    new_initializers = []
    replaced_names = set()
    for i, (concat, base, phases, shape, old_nodes) in enumerate(replacements):
        _, _, _, channels = shape
        channels //= 4  # the Concat output has 4x the input channels
        weight = np.zeros((4 * channels, channels, 2, 2), np.float32)
        for q, (dy, dx) in enumerate(phases):
            for ch in range(channels):
                weight[q * channels + ch, ch, dy, dx] = 1.0
        wname = "pm_sd_w_%d" % i
        new_initializers.append(numpy_helper.from_array(weight, wname))
        xt, yc = "pm_sd_xt_%d" % i, "pm_sd_yc_%d" % i
        new_nodes.append(helper.make_node("Transpose", [base], [xt], perm=[0, 3, 1, 2], name="pm_sd_t0_%d" % i))
        new_nodes.append(helper.make_node("Conv", [xt, wname], [yc], name="pm_sd_conv_%d" % i,
                                          strides=[2, 2], pads=[0, 0, 0, 0], group=1))
        new_nodes.append(helper.make_node("Transpose", [yc], [concat.output[0]], perm=[0, 2, 3, 1], name="pm_sd_t1_%d" % i))
        replaced_names.add(concat.name)
        replaced_names.update(old_nodes)

    final_nodes = [n for n in g.node if n.name not in replaced_names]
    pending = final_nodes + new_nodes
    ordered = []
    produced = {i.name for i in g.initializer} | {i.name for i in g.input} | {i.name for i in new_initializers}
    while pending:
        rest = []
        for n in pending:
            if all(x == "" or x in produced for x in n.input):
                ordered.append(n)
                produced.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(pending):
            raise RuntimeError("cannot topologically order: " + ", ".join(n.name for n in rest[:4]))
        pending = rest

    graph = helper.make_graph(ordered, g.name, list(g.input), list(g.output),
                              initializer=[i for i in list(g.initializer) + new_initializers if i.name in produced])
    out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-patch-merging-conv")
    out.ir_version = model.ir_version
    del out.graph.value_info[:]
    onnx.checker.check_model(out)
    onnx.save(out, args.dst)
    print("rewrote %d Patch Merging blocks, %d nodes -> %d nodes" % (len(replacements), len(g.node), len(ordered)))

    if args.check:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        inp = onnx.load(args.src).graph.input[0]
        dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        x = np.fromfile(args.check, np.float32).reshape(dims)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        a = ort.InferenceSession(args.src, so, providers=["CPUExecutionProvider"])
        b = ort.InferenceSession(args.dst, so, providers=["CPUExecutionProvider"])
        names = [o.name for o in a.get_outputs()]
        ya = a.run(names, {inp.name: x})
        yb = b.run(names, {inp.name: x})
        for name, u, v in zip(names, ya, yb):
            u = u.astype(np.float64)
            v = v.astype(np.float64)
            cos = float((u.ravel() @ v.ravel()) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30))
            print("ORT %s: cos %.9f maxdiff %.6g nonfinite %d" % (
                name, cos, float(np.abs(u - v).max()), int((~np.isfinite(v)).sum())))


if __name__ == "__main__":
    main()
