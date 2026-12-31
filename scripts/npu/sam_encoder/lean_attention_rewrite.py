"""Rewrite SAM's global attention to run over blocks of query positions.

`sam_vit_b_01ec64_encoder.onnx` attends globally in transformer blocks 2, 5, 8
and 11. For each of them ONNX Runtime materialises four [12, 4096, 4096]
tensors in a row - the scores, the two relative-position additions and the
softmax output - 805 MB each, 3.2 GB alive at once. On a 12 GB phone that kills
the app as soon as a subject mask is requested (BUG-2026-12-30-M04).

Softmax is taken over the keys, so queries can be processed in blocks: for each
block of `--rows` consecutive query positions the scores, the two bias
additions, the softmax and the product with the values are computed on a
[12, rows, 4096] tensor (100 MB for 512 rows) and the block outputs are
concatenated. The result is the same attention, block for block; only the
order of allocation changes. Everything else in the graph is untouched
(the int8 QKV projection, the relative-position einsums, the window blocks).

usage: lean_attention_rewrite.py in.onnx out.onnx [--rows 512]
"""
import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def i64(values):
    return np.asarray(values, dtype=np.int64)


def attr_ints(node, name, default=None):
    for attribute in node.attribute:
        if attribute.name == name:
            return list(attribute.ints)
    return default


class Block:
    """The attention core of one global-attention block."""

    def __init__(self, graph, prefix):
        self.prefix = prefix
        local = {n.name[len(prefix):]: n for n in graph.node if n.name.startswith(prefix)}
        producer = {out: n for n in graph.node for out in n.output}
        # The 1024 x 1024 input gives a 64 x 64 token grid: 4096 tokens in the
        # global blocks (the shapes in the graph are computed, not constants).
        self.grid = 64
        self.tokens = 4096
        self.q = local["Squeeze"].output[0]       # [12, 4096, 64]
        self.k_t = local["Transpose_1"].output[0]  # [12, 64, 4096]
        self.v = local["Squeeze_2"].output[0]     # [12, 4096, 64]
        self.scale = producer[local["MatMul"].input[0]].input[1]  # the scalar of Mul_2
        if producer[local["MatMul"].input[0]].op_type != "Mul":
            raise SystemExit(prefix + ": scores are not q * scale @ k^T")
        self.rel_h = local["Add_2"].input[1]      # [12, 64, 64, 64, 1]
        self.rel_w = local["Add_3"].input[1]      # [12, 64, 64, 1, 64]
        if producer[self.rel_h].op_type != "Unsqueeze" or producer[self.rel_w].op_type != "Unsqueeze":
            raise SystemExit(prefix + ": unexpected relative-position operands")
        self.out = local["MatMul_1"].output[0]    # [12, 4096, 64]
        self.replaced = {local[name].name for name in ("Mul_2", "MatMul", "Reshape_3", "Add_2", "Add_3", "Reshape_4", "Softmax", "MatMul_1")}


def rewrite(block, rows):
    nodes = []
    name = block.prefix + "lean/"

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

    if block.tokens % rows or rows % block.grid:
        raise SystemExit("rows must be a multiple of the grid side %d and divide %d" % (block.grid, block.tokens))
    line = block.grid      # one grid row of queries
    outputs = []
    for start in range(0, block.tokens, rows):
        stop = start + rows
        tag = "q%d_" % start
        q = slice_node(block.q, start, stop, 1, tag + "q")
        q = node("Mul", [q, block.scale], tag + "qs")
        scores = node("MatMul", [q, block.k_t], tag + "s")                     # [12, rows, 4096]
        scores = node("Reshape", [scores, const([12, rows // line, line, block.grid, block.grid], tag + "r3_shape")], tag + "r3")
        rel_h = slice_node(block.rel_h, start // line, stop // line, 1, tag + "rh")
        rel_w = slice_node(block.rel_w, start // line, stop // line, 1, tag + "rw")
        scores = node("Add", [scores, rel_h], tag + "a2")
        scores = node("Add", [scores, rel_w], tag + "a3")
        scores = node("Reshape", [scores, const([12, rows, block.tokens], tag + "r4_shape")], tag + "r4")
        scores = node("Softmax", [scores], tag + "sm", axis=-1)
        outputs.append(node("MatMul", [scores, block.v], tag + "o"))           # [12, rows, 64]
    if len(outputs) == 1:
        return nodes, outputs[0]
    return nodes, node("Concat", outputs, "out", axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--rows", type=int, default=512, help="query positions per block (multiple of 64)")
    parser.add_argument("--blocks", default="2,5,8,11", help="indices of the global-attention transformer blocks")
    args = parser.parse_args()

    model = onnx.load(args.source)
    graph = model.graph
    suffix = "MatMul_1"
    prefixes = sorted(n.name[: -len(suffix)] for n in graph.node if n.name.endswith(suffix))
    global_blocks = {int(b) for b in args.blocks.split(",")}
    replaced = set()
    replaced_outputs = set()
    additions = []
    for prefix in prefixes:
        if int(prefix.split("blocks.")[1].split("/")[0]) not in global_blocks:
            print("%s: window attention, left unchanged" % prefix)
            continue
        block = Block(graph, prefix)
        nodes, out = rewrite(block, args.rows)
        replaced |= block.replaced
        replaced_outputs |= {out for n in graph.node if n.name in block.replaced for out in n.output}
        replaced_outputs.discard(block.out)
        additions.append((block.out, nodes))
        print(
            "%s: %d tokens, %d blocks of %d rows, %d nodes replaced by %d"
            % (prefix, block.tokens, block.tokens // args.rows, args.rows, len(block.replaced), len(nodes))
        )
    kept = [n for n in graph.node if n.name not in replaced]
    new_output = {old: nodes[-1].output[0] for old, nodes in additions}
    for node in kept:
        for index, name in enumerate(node.input):
            if name in new_output:
                node.input[index] = new_output[name]
            elif name in replaced_outputs:
                raise SystemExit("a replaced tensor is still read by " + node.name)
    # The original node order is topological; each block's nodes go right
    # before the node that reads the block output.
    for nodes in (nodes for _, nodes in additions):
        consumer = next(i for i, n in enumerate(kept) if nodes[-1].output[0] in n.input)
        kept[consumer:consumer] = nodes
    del graph.node[:]
    graph.node.extend(kept)
    onnx.checker.check_model(model)
    onnx.save(model, args.target)
    print("nodes: %d, saved %s" % (len(graph.node), args.target))


if __name__ == "__main__":
    main()
