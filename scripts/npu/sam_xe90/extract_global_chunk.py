"""Extract one SAM global query chunk or whole window block from the full graph.

The dynamic-one chain used to influence whole-graph partitioning is replaced by
its exact constant value 1, leaving only the block activation as graph input.
usage: extract_global_chunk.py <sam_chunk.onnx> <out.onnx> [--block 2] [--chunk 0]
       [--whole-block] [--verify-full]
--verify-full exposes the block input/selected output on the full graph, runs it
on a zero image, then requires the extracted graph to reproduce it bitwise.
"""
import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--verify-full", action="store_true")
    ap.add_argument("--chain-output", action="store_true", help="emit the chain's [1,12,1024,64] head-first output")
    ap.add_argument("--whole-block", action="store_true", help="extract a whole window block instead of one global chunk")
    a = ap.parse_args()
    if a.whole_block and a.chain_output:
        ap.error("--whole-block cannot be combined with --chain-output")
    model = shape_inference.infer_shapes(onnx.load(a.src), check_type=False, strict_mode=False)
    g = model.graph
    nodes = list(g.node)
    producers = {o: n for n in nodes for o in n.output}
    values = list(g.value_info) + list(g.input) + list(g.output)
    shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim] for v in values}
    types = {v.name: v.type.tensor_type.elem_type for v in values}
    for init in g.initializer:
        shapes.setdefault(init.name, list(init.dims))
        types.setdefault(init.name, init.data_type)
    inits = {i.name: i for i in g.initializer}
    prefix = f"/image_encoder/blocks.{a.block}/attn/"
    if a.whole_block:
        full_output = f"/image_encoder/blocks.{a.block}/Add_3_output_0"
        if full_output not in producers:
            raise RuntimeError(f"whole-block output not found: {full_output}")
    else:
        concat = next(n for n in nodes if n.name == prefix + "chunk_concat")
        full_output = concat.input[a.chunk]
    output = full_output
    source_output = full_output
    if a.chain_output:
        # The full graph turns attention back to NHWC for its Concat. The 29-step
        # chain instead stops three nodes earlier, immediately after the existing
        # head-first [1,12,1024,64] Reshape.
        reshape6 = producers[full_output]
        transpose2_s2 = producers[reshape6.input[0]]
        transpose2_s1 = producers[transpose2_s2.input[0]]
        source = producers[transpose2_s1.input[0]]
        if source.op_type != "Reshape" or shapes.get(source.output[0]) != [1, 12, 1024, 64]:
            raise RuntimeError("cannot locate the chain's head-first attention output")
        source_output = source.output[0]
        output = f"sam4d_ch{a.block}_oc{a.chunk}"
        source.output[0] = output
        shapes[output] = [1, 12, 1024, 64]
        types[output] = TensorProto.FLOAT
    norm = next(n for n in nodes if n.name == f"/image_encoder/blocks.{a.block}/norm1/LayerNormalization")
    block_input = norm.input[0]
    selected = set()
    stack = [source_output]
    while stack:
        tensor = stack.pop()
        if tensor == block_input:
            continue
        node = producers.get(tensor)
        if node is None or node.name in selected:
            continue
        selected.add(node.name)
        stack.extend(node.input)
    ordered = [n for n in nodes if n.name in selected]
    dynamic = next(n for n in ordered if n.name == "/dynamic_one/add_n")
    dynamic_output = dynamic.output[0]
    dynamic_name = "/npu_rw/extracted_dynamic_one"
    kept = [n for n in ordered if not n.name.startswith("/dynamic_one/")]
    for node in kept:
        node.input[:] = [dynamic_name if i == dynamic_output else i for i in node.input]
    used_inits = {i for n in kept for i in n.input if i in inits}
    graph_inits = [inits[i] for i in sorted(used_inits)]
    graph_inits.append(numpy_helper.from_array(np.ones([1], np.float32), dynamic_name))
    produced = {o for n in kept for o in n.output}
    required = sorted({i for n in kept for i in n.input if i and i not in produced and i not in used_inits and i != dynamic_name})
    if required != [block_input]:
        raise RuntimeError(f"unexpected extracted graph boundary: {required}")
    vi = lambda name: helper.make_tensor_value_info(name, types.get(name, TensorProto.FLOAT), shapes.get(name))
    graph_name = f"sam_block{a.block}" if a.whole_block else f"sam_blk{a.block}_chunk{a.chunk}"
    graph = helper.make_graph(kept, graph_name, [vi(block_input)], [vi(output)], graph_inits)
    result = helper.make_model(graph, opset_imports=list(model.opset_import))
    result.ir_version = model.ir_version
    onnx.checker.check_model(result)
    onnx.save(result, a.dst)
    from collections import Counter
    kind = "whole block" if a.whole_block else f"chunk={a.chunk}"
    print(f"extracted block={a.block} {kind}: {len(ordered)} -> {len(kept)} nodes, input={block_input}, output={output}")
    print("ops:", dict(Counter(n.op_type for n in kept)))
    if a.verify_full:
        verify_full(onnx.load(a.src), result, block_input, full_output, a.chain_output)


def verify_full(full, extracted, block_input, full_output, chain_output):
    import onnxruntime as ort
    full.graph.output.add().CopyFrom(helper.make_tensor_value_info(block_input, TensorProto.FLOAT, None))
    full.graph.output.add().CopyFrom(helper.make_tensor_value_info(full_output, TensorProto.FLOAT, None))
    full_session = ort.InferenceSession(full.SerializeToString(), providers=["CPUExecutionProvider"])
    feeds = {}
    for inp in full_session.get_inputs():
        dtype = np.uint8 if inp.type == "tensor(uint8)" else np.float32
        feeds[inp.name] = np.zeros([d if isinstance(d, int) else 1 for d in inp.shape], dtype=dtype)
    values = full_session.run([block_input, full_output], feeds)
    session = ort.InferenceSession(extracted.SerializeToString(), providers=["CPUExecutionProvider"])
    actual = session.run(None, {block_input: values[0]})[0]
    expected = values[1]
    if chain_output:
        expected = expected.reshape(1, 16, 64, 12, 64).transpose(0, 3, 1, 2, 4).reshape(1, 12, 1024, 64)
    if not np.array_equal(expected, actual):
        raise RuntimeError(f"extracted chunk mismatch: maxdiff={np.abs(expected - actual).max()}")
    print(f"full-graph ORT verify: extracted output bit-identical, NaN/Inf={np.count_nonzero(~np.isfinite(actual))}")


if __name__ == "__main__":
    main()
