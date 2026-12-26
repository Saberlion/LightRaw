"""Chunk the window attention of every SAM ViT-b block so that one block fits
in the device's intermediate-memory limit.

One transformer block already needs 2.44 GB of intermediate memory on XE90:
the attention scores are [12 heads, 4096, 4096] for the four blocks with global
attention and [14 heads, 196, 196] x 300 windows for the others, and about six
such tensors are live at once. That is above the device limit, so neither the
whole graph nor a per-block split can run. This rewrites each block:

* window blocks (qkv output [25, 196, 3C]): the whole attention between the
  qkv projection and the output projection is computed in `chunks` slices of
  windows (a chunk must hold a multiple of 12 windows);
* global blocks (qkv output [1, 64, 64, 3C]): only the query path is chunked
  into `global_chunks` slices of rows; keys and values are computed once.

usage: 3_chunk_attention.py <in.onnx> <out.onnx> <chunks> [global_chunks]
"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst, chunks = sys.argv[1], sys.argv[2], int(sys.argv[3])
gchunks = int(sys.argv[4]) if len(sys.argv) > 4 else 4
WINDOWS, TOKENS = 300, 4096
if WINDOWS % chunks or (WINDOWS // chunks) % 12:
    raise SystemExit("chunks must divide %d into multiples of 12 windows (5 or 25)" % WINDOWS)
if TOKENS % gchunks or (TOKENS // gchunks) % 64:
    raise SystemExit("global_chunks must divide %d into multiples of 64 tokens" % TOKENS)
model = onnx.load(src)
inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
          for v in list(inferred.graph.value_info) + list(inferred.graph.input)}
nodes = list(model.graph.node)
by_out = {o: n for n in nodes for o in n.output}
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        cons[i].append(n)
init_arrays = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
init_names = set(init_arrays)
blocks = sorted({int(n.name.split("/blocks.")[1].split("/")[0]) for n in nodes
                 if "/blocks." in n.name and n.name.split("/blocks.")[1].split("/")[0].isdigit()})


def reach(first, stop):
    """Nodes on a path from tensor `first` to tensor `stop` (inclusive of the producer of stop)."""
    found, frontier = [], [first]
    while frontier:
        t = frontier.pop()
        for c in cons[t]:
            if c in found:
                continue
            found.append(c)
            frontier.extend(o for o in c.output if o != stop)
    found.sort(key=nodes.index)
    return found


def add_init(name, values, dtype=np.int64):
    if name not in {i.name for i in new_inits}:
        new_inits.append(numpy_helper.from_array(np.array(values, dtype), name))


def clone_with(mapping, n, suffix):
    clone = onnx.NodeProto()
    clone.CopyFrom(n)
    clone.name = n.name + suffix
    mapping.update({o: o + suffix for o in n.output})
    clone.input[:] = [mapping.get(i, i) for i in n.input]
    clone.output[:] = [mapping[o] for o in n.output]
    return clone


def producers_of(tensor):
    """Nodes that produce `tensor` from constants (the chain behind a table operand)."""
    found, frontier = [], [tensor]
    while frontier:
        producer = by_out.get(frontier.pop())
        if producer is not None and producer not in found and not producer.name.startswith("/dynamic_one/"):
            found.append(producer)
            frontier.extend(i for i in producer.input if i not in init_arrays)
    return found


drop, new_nodes, new_inits = set(), [], []
for b in blocks:
    prefix = "/image_encoder/blocks.%d/attn/" % b
    qkv = by_out.get(prefix + "qkv/Add_output_0")
    proj = next((n for n in nodes if n.name.startswith(prefix + "proj/") and n.op_type == "MatMul"), None)
    if qkv is None or proj is None:
        raise SystemExit("block %d: qkv/proj not found" % b)
    start, end = qkv.output[0], proj.input[0]
    region = reach(start, end)
    region_names = {n.name for n in region}
    if end not in {o for n in region for o in n.output}:
        raise SystemExit("block %d: projection input is not produced inside the attention region" % b)
    for n in region:
        for o in n.output:
            if any(c.name not in region_names and c is not proj for c in cons[o]):
                raise SystemExit("block %d: tensor %s is used outside the attention region" % (b, o))
    outs = []
    if shapes[start][0] != 1:
        # ---- window block: slice the region input along the window axis ----
        # both relative-position tables are expanded over the windows, so their
        # preparation nodes are cloned per chunk as well
        for mm in (n for n in region if n.op_type == "MatMul" and n.name.endswith("_ein_mm")):
            region = sorted(region + producers_of(mm.input[1]), key=nodes.index)
        drop.update(region_names)
        sizes = prefix + "chunk_split_sizes"
        add_init(sizes, [WINDOWS // 12 // chunks] * chunks)
        sliced_names = [prefix + "chunk_in_%d" % c for c in range(chunks)]
        new_nodes.append(helper.make_node("Split", [start, sizes], sliced_names, axis=0, name=prefix + "chunk_split"))
        for c in range(chunks):
            windows = WINDOWS // chunks
            mapping = {start: sliced_names[c]}
            for n in region:
                clone = clone_with(mapping, n, "_c%d" % c)
                # the export writes the window count as 300 in some shapes and as 25 (= 300 / 12) in others
                for k, i in enumerate(clone.input):
                    arr = init_arrays.get(i)
                    if arr is not None and arr.dtype.kind in "iu" and (WINDOWS in arr or WINDOWS // 12 in arr):
                        name = i + "_chunk%d" % c
                        add_init(name, np.where(arr == WINDOWS, windows, np.where(arr == WINDOWS // 12, windows // 12, arr)).astype(arr.dtype), arr.dtype)
                        clone.input[k] = name
                # the flattened batch of the relative-position MatMuls is windows x 14
                window_fixes = {"Transpose_s3": {0: 3 * windows // 12}}  # qkv transpose: merged [heads x windows] axis
                tail = n.name.rsplit("/", 1)[-1]
                if tail in ("Einsum_ein_ra3", "Einsum_ein_rb3", "Einsum_1_ein_ra3", "Einsum_1_ein_rb3"):
                    for k, i in enumerate(clone.input):
                        arr = init_arrays.get(i)
                        if arr is not None and arr.dtype.kind in "iu":
                            values = np.array(arr)
                            values.reshape(-1)[0] = windows * 14
                            name = i + "_chunk%d" % c
                            add_init(name, values, arr.dtype)
                            clone.input[k] = name
                elif tail in window_fixes:
                    for k, i in enumerate(clone.input):
                        arr = init_arrays.get(i)
                        if arr is not None and arr.dtype.kind in "iu":
                            values = np.array(arr)
                            for ax, val in window_fixes[tail].items():
                                values.reshape(-1)[ax] = val
                            name = i + "_chunk%d" % c
                            add_init(name, values, arr.dtype)
                            clone.input[k] = name
                new_nodes.append(clone)
            outs.append(mapping[end])
        concat_axis = 0
    else:
        # ---- global block: keep keys/values once, chunk the query path by rows ----
        split = next(n for n in region if n.op_type == "Split")
        q = split.output[0]
        q_region = reach(q, end)
        # the row table is sliced per chunk, so the nodes that prepare it must be cloned too
        row_mm = next(n for n in q_region if n.name.endswith("/Einsum_ein_mm"))
        q_region = sorted(q_region + producers_of(row_mm.input[1]), key=nodes.index)
        once = [n for n in region if n not in q_region]
        drop.update(n.name for n in q_region)
        rows, tokens = TOKENS // gchunks // 64, TOKENS // gchunks
        sizes = prefix + "q_split_sizes"
        add_init(sizes, [tokens] * gchunks)
        axis = shapes[q].index(TOKENS)
        sliced_names = [prefix + "q_in_%d" % c for c in range(gchunks)]
        new_nodes.append(helper.make_node("Split", [q, sizes], sliced_names, axis=axis, name=prefix + "q_split"))
        # shape constants that mention the query extent, by producing node name: axis -> value
        fixes = {"Reshape_3": {1: rows}, "Reshape_2": {1: rows}, "Reshape_4": {1: tokens}, "Reshape_5": {2: rows}, "Reshape_6": {1: rows}}
        # both relative-position terms follow the query rows; the row table (Einsum)
        # is sliced with them, the column table (Einsum_1) keeps all 64 columns as its batch
        fixes["Einsum_ein_ra3"] = {0: 12 * rows}
        fixes["Einsum_ein_rb3"] = {0: 12 * rows}
        fixes["Einsum_ein_rback"] = {1: rows}
        fixes["Einsum_1_ein_ra3"] = {1: rows}
        fixes["Einsum_1_ein_rback"] = {2: rows}  # its batch holds the 64 query columns; rows come third
        # the 4-D rewrites of the qkv and output transposes carry the query extent in their shapes
        fixes["Transpose_s0"] = {1: tokens}
        fixes["Transpose_s2"] = {2: tokens}
        fixes["Transpose_s3"] = {1: tokens}
        fixes["Transpose_s4"] = {3: tokens}
        fixes["Transpose_2_s0"] = {2: rows * 64}
        fixes["Transpose_2_s2"] = {1: rows}
        for c in range(gchunks):
            mapping = {q: sliced_names[c]}
            for n in q_region:
                clone = clone_with(mapping, n, "_g%d" % c)
                if n.name.endswith("/Einsum_ein_tile_b"):
                    # the row-relative-position table follows the query rows: slice it before
                    # it is expanded to the batch shape (the column table is left untouched)
                    table = clone.input[0]
                    s_name, e_name, a_name = prefix + "relh_s_%d" % c, prefix + "relh_e_%d" % c, prefix + "relh_a_%d" % c
                    add_init(s_name, [c * rows])
                    add_init(e_name, [(c + 1) * rows])
                    add_init(a_name, [1])
                    table_c = prefix + "relh_in_%d" % c
                    new_nodes.append(helper.make_node("Slice", [table, s_name, e_name, a_name], [table_c], name=prefix + "relh_slice_%d" % c))
                    clone.input[0] = table_c
                for suffix, changes in fixes.items():
                    if n.name.rsplit("/", 1)[-1] == suffix:
                        for k, i in enumerate(clone.input):
                            arr = init_arrays.get(i)
                            if arr is not None and arr.dtype.kind in "iu":
                                values = np.array(arr)
                                for ax, val in changes.items():
                                    values.reshape(-1)[ax] = val
                                name = i + "_g%d" % c
                                add_init(name, values, arr.dtype)
                                clone.input[k] = name
                new_nodes.append(clone)
            outs.append(mapping[end])
        concat_axis = 1
        print("block %d (global): %d query-path nodes -> %d chunks, %d nodes kept once" % (b, len(q_region), gchunks, len(once)))
    end_chunked = end + "_chunked"
    new_nodes.append(helper.make_node("Concat", outs, [end_chunked], axis=concat_axis, name=prefix + "chunk_concat"))
    for consumer in nodes:
        for k, i in enumerate(consumer.input):
            if i == end:
                consumer.input[k] = end_chunked
    if shapes[start][0] != 1:
        print("block %d: %d attention nodes -> %d chunks" % (b, len(region), chunks))

kept = [n for n in nodes if n.name not in drop]
# topological sort: the chunk copies are appended at the end of the node list
pending = kept + new_nodes
order, produced = [], init_names | {i.name for i in new_inits} | {i.name for i in model.graph.input} | {o for n in nodes if n.op_type == "Constant" for o in n.output}
while pending:
    rest = []
    for n in pending:
        if all(i == "" or i in produced for i in n.input):
            order.append(n)
            produced.update(n.output)
        else:
            rest.append(n)
    if len(rest) == len(pending):
        raise SystemExit("cycle or missing producer at: " + ", ".join(n.name for n in rest[:3]))
    pending = rest
graph = helper.make_graph(order, model.graph.name, list(model.graph.input), list(model.graph.output),
                          initializer=list(model.graph.initializer) + new_inits)
out = helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-sam-chunked")
onnx.checker.check_model(out)
onnx.save(out, dst)
print("nodes", len(nodes), "->", len(order))
