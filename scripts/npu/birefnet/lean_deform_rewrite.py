"""Rewrite the exported deformable convolution of BiRefNet into a lean per-kernel-position form.

torchvision's ONNX export of `deform_conv2d` (the `aspp_deforms.*.atrous_conv`
scopes of the decoder) materialises the sampled input for every bilinear tap as
a `[1, 1, C, K, H, W]` tensor (K = kernel positions, 49 for the 7x7 kernel) and
feeds the sum to a strided 7x7 convolution. On the 1/4-resolution decoder block
(256x256) each of those tensors is 784 MB and six of them are alive at once;
the strided convolution adds an 822 MB im2col buffer on ARM, where ONNX
Runtime has no blocked-channel convolution. One cold run of the fp32 model
peaks at 6.9 GB of RSS on a Mate 80 (BUG-2026-12-30-P08); 12 GB phones kill the
app before the mask exists.

This rewrite computes the same sum in a different order: for each group of
kernel positions it gathers the four taps, applies the bilinear weights and the
modulation, and immediately contracts the group into the running output with a
1x1 convolution (a GEMM, no im2col). The sampling tensors stay within
`--budget-mb` per group. The weights are not touched.

usage: lean_deform_rewrite.py in.onnx out.onnx [--budget-mb 32]
"""
import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def i64(values):
    return np.asarray(values, dtype=np.int64)


class Graph:
    def __init__(self, graph):
        self.graph = graph
        self.producer = {out: n for n in graph.node for out in n.output}
        self.consumer = {}
        for n in graph.node:
            for name in n.input:
                self.consumer.setdefault(name, []).append(n)

    def constant(self, name):
        node = self.producer.get(name)
        if node is not None and node.op_type == "Constant":
            return numpy_helper.to_array(node.attribute[0].t)
        return numpy_helper.to_array(next(t for t in self.graph.initializer if t.name == name))

    def downstream(self, output):
        """Every node that (transitively) reads `output`."""
        seen = []
        stack = list(self.consumer.get(output, []))
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.append(node)
            for out in node.output:
                stack.extend(self.consumer.get(out, []))
        return seen

    def is_gathered(self, name):
        """Whether `name` is a sampled tensor: Reshape <- Transpose <- GatherND."""
        node = self.producer.get(name)
        for kind in ("Reshape", "Transpose"):
            if node is None or node.op_type != kind:
                return False
            node = self.producer.get(node.input[0])
        return node is not None and node.op_type == "GatherND"


class Scope:
    """One `atrous_conv` scope of the exported deformable convolution."""

    def __init__(self, graph, prefix):
        self.prefix = prefix
        local = {n.name[len(prefix):]: n for n in graph.graph.node if n.name.startswith(prefix)}
        self.conv = local["Conv"]
        attrs = {a.name: list(a.ints) for a in self.conv.attribute if a.type == onnx.AttributeProto.INTS}
        kernel = attrs.get("kernel_shape", [0])
        if len(kernel) != 2 or kernel[0] != kernel[1] or attrs.get("strides") != kernel or kernel[0] not in (1, 3, 7):
            raise SystemExit("%s: unexpected Conv attributes %s" % (prefix, attrs))
        if kernel[0] == 1:
            # A single kernel position: the exported graph is already lean.
            self.positions, self.replaced = 1, set()
            return
        self.weight = self.conv.input[1]
        self.bias_add = graph.consumer[self.conv.output[0]][0]

        # Sum(Mul(w0, g0), ...): bilinear weight [1,1,1,K,H,W] x sampled
        # [1,1,K*H*W,64] (Reshape <- Transpose <- GatherND(index tensor))
        self.taps = []
        for term in local["Sum"].input:
            inputs = list(graph.producer[term].input)
            if graph.is_gathered(inputs[0]):
                inputs.reverse()
            reshape = graph.producer[inputs[1]]
            transpose = graph.producer[reshape.input[0]]
            gather = graph.producer[transpose.input[0]]
            self.taps.append((inputs[0], gather.input[1]))
        modulated = graph.consumer[local["Sum"].output[0]][0]
        self.modulation = next(name for name in modulated.input if name != local["Sum"].output[0])
        gather = next(n for n in local.values() if n.op_type == "GatherND")
        self.padded = gather.input[0]
        # Reshape_5 carries [1, 1, C, Hp, Wp]; Reshape_8 carries [1, 1, C, K, H, W].
        self.channels = int(graph.constant(graph.producer[graph.producer[self.padded].input[0]].input[1])[2])
        gathered_reshape = graph.consumer[graph.consumer[gather.output[0]][0].output[0]][0]
        dims = graph.constant(gathered_reshape.input[1])
        self.positions, self.height, self.width = int(dims[3]), int(dims[4]), int(dims[5])
        if self.positions != kernel[0] * kernel[0]:
            raise SystemExit("%s: %d kernel positions for a %dx%d kernel" % (prefix, self.positions, kernel[0], kernel[1]))

        replaced = set()
        for _, indices in self.taps:
            replaced.update(n.name for n in graph.downstream(indices))
        replaced.update(n.name for n in graph.downstream(local["Sum"].output[0]))
        replaced.add(self.conv.name)
        self.replaced = {name for name in replaced if name.startswith(prefix) and name != self.bias_add.name}


def rewrite_scope(graph, scope, group):
    """Build the per-group nodes for one scope; the last node feeds the bias add."""
    hw = scope.height * scope.width
    name = scope.prefix + "lean/"
    nodes = []
    additions = []

    def node(op_type, inputs, suffix, **attrs):
        out = name + suffix
        nodes.append(helper.make_node(op_type, inputs, [out], name=out, **attrs))
        return out

    def const(values, suffix):
        array = i64(values)
        out = name + suffix
        nodes.append(
            helper.make_node(
                "Constant",
                [],
                [out],
                name=out,
                value=helper.make_tensor(name=out, data_type=TensorProto.INT64, dims=array.shape, vals=array.reshape(-1).tolist()),
            )
        )
        return out

    def slice_node(source, start, stop, axis, suffix):
        return node("Slice", [source, const([start], suffix + "_s"), const([stop], suffix + "_e"), const([axis], suffix + "_ax")], suffix)

    # weight [M, C, 7, 7] -> [M, C, K]
    weight = node("Reshape", [scope.weight, const([-1, scope.channels, scope.positions], "w_shape")], "w_flat")
    head = list(nodes)
    accumulator = None
    groups = []
    for start in range(0, scope.positions, group):
        stop = min(start + group, scope.positions)
        tag = "k%d_" % start
        first_node = len(nodes)
        terms = []
        for tap, (tap_weight, indices) in enumerate(scope.taps):
            gathered = node("GatherND", [scope.padded, slice_node(indices, start * hw, stop * hw, 2, tag + "i%d" % tap)], tag + "g%d" % tap, batch_dims=2)
            weight_term = slice_node(tap_weight, start, stop, 3, tag + "w%d" % tap)
            weight_term = node("Reshape", [weight_term, const([1, 1, (stop - start) * hw, 1], tag + "w%d_shape" % tap)], tag + "wr%d" % tap)
            terms.append(node("Mul", [gathered, weight_term], tag + "t%d" % tap))
        sampled = terms[0] if len(terms) == 1 else node("Sum", terms, tag + "v")
        modulation = slice_node(scope.modulation, start, stop, 3, tag + "m")
        modulation = node("Reshape", [modulation, const([1, 1, (stop - start) * hw, 1], tag + "m_shape")], tag + "mr")
        modulated = node("Mul", [sampled, modulation], tag + "vm")
        # [1, 1, G*H*W, C] -> [1, G, H*W, C] -> [1, G, C, H*W] -> [1, G*C, H, W]:
        # the fused channel is position-major (g * C + c).
        tensor = node("Reshape", [modulated, const([1, stop - start, hw, scope.channels], tag + "r1_shape")], tag + "r1")
        tensor = node("Transpose", [tensor], tag + "tr", perm=[0, 1, 3, 2])
        tensor = node("Reshape", [tensor, const([1, (stop - start) * scope.channels, scope.height, scope.width], tag + "r2_shape")], tag + "r2")
        # The weight slice [M, C, G] is channel-major; match the fused channel.
        group_weight = slice_node(weight, start, stop, 2, tag + "wg")
        group_weight = node("Transpose", [group_weight], tag + "wgt", perm=[0, 2, 1])
        group_weight = node("Reshape", [group_weight, const([-1, (stop - start) * scope.channels, 1, 1], tag + "wg_shape")], tag + "wgr")
        part = node("Conv", [tensor, group_weight], tag + "c", kernel_shape=[1, 1], strides=[1, 1])
        groups.append(nodes[first_node:])
        if accumulator is None:
            accumulator = part
        else:
            accumulator = node("Add", [accumulator, part], tag + "acc")
            additions.append(nodes.pop())
    # ONNX Runtime orders a node's inputs by index and explores the largest one
    # first (Graph::ReverseDFSFrom), so the graph's node order decides when a
    # group runs: stored last-to-first, with the running sum appended in order,
    # each group's convolution executes right before the addition that reads
    # it, instead of all convolutions up front (49 x 64 MB alive at once).
    return head + [n for group_nodes in reversed(groups) for n in group_nodes] + additions


def eliminate_dead_code(graph):
    """Drop nodes whose outputs nothing reads (not graph outputs)."""
    nodes = list(graph.graph.node)
    outputs = {o.name for o in graph.graph.output}
    while True:
        used = {name for n in nodes for name in n.input} | outputs
        alive = [n for n in nodes if any(out in used for out in n.output)]
        if len(alive) == len(nodes):
            del graph.graph.node[:]
            graph.graph.node.extend(nodes)
            return len(nodes)
        nodes = alive


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--budget-mb", type=float, default=32.0, help="largest sampling tensor per group of kernel positions")
    args = parser.parse_args()

    model = onnx.load(args.source)
    graph = Graph(model.graph)
    # Only the deformable scopes have a GatherND; the plain atrous convolutions
    # of the ASPP share the directory name.
    suffix = "atrous_conv/GatherND"
    prefixes = sorted(n.name[: -len("GatherND")] for n in model.graph.node if n.name.endswith(suffix))
    scopes = [Scope(graph, prefix) for prefix in prefixes]
    replaced = set().union(*(scope.replaced for scope in scopes))
    bias_feeds = {scope.conv.output[0]: scope for scope in scopes}
    kept = [n for n in model.graph.node if n.name not in replaced]
    added = []
    for scope in scopes:
        if scope.positions == 1:
            print("%s: 1x1 kernel, left unchanged" % scope.prefix)
            continue
        per_position = scope.height * scope.width * scope.channels * 4
        group = max(
            g
            for g in range(1, scope.positions + 1)
            if scope.positions % g == 0 and g * per_position <= args.budget_mb * 2**20
        )
        nodes = rewrite_scope(graph, scope, group)
        for n in kept:
            for index, name in enumerate(n.input):
                if name == scope.conv.output[0]:
                    n.input[index] = nodes[-1].output[0]
        # The original order is topological: the new nodes go where the
        # strided convolution was, ahead of the bias add that reads them.
        kept[kept.index(scope.bias_add):kept.index(scope.bias_add)] = nodes
        print(
            "%s: %dx%d, %d positions, group size %d (%.1f MB per sampling tensor), %d nodes replaced by %d"
            % (scope.prefix, scope.width, scope.height, scope.positions, group, group * per_position / 2**20, len(scope.replaced), len(nodes))
        )
    del model.graph.node[:]
    model.graph.node.extend(kept)
    count = eliminate_dead_code(graph)
    onnx.checker.check_model(model)
    onnx.save(model, args.target)
    print("nodes: %d, saved %s" % (count, args.target))


if __name__ == "__main__":
    main()
