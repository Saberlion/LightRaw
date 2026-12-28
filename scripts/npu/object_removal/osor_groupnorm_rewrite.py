"""Rewrite OSOR's GroupNorm blocks for the XE90 `.om` memory assigner.

The exported graphs implement GroupNorm as

    Reshape(NCHW -> [1,32,g*H*W]) -> InstanceNormalization
      -> optional identity Mul -> Reshape(back to NCHW) -> Mul(gamma) -> Add(beta)

On XE90, a rank-changing Reshape or a 3-D elementwise op reserves roughly
8–9 times the activation bytes.  A 288 MiB activation therefore exceeds
INT_MAX in GetAvailableMemOffset, and a 144 MiB one exceeds the ~1 GiB DMA
allocation limit in InitMemory.

This script splits large blocks along channels, keeping every original group
intact.  Each chunk runs the original Reshape -> InstanceNormalization ->
Reshape -> gamma/beta sequence, so the group statistics are unchanged while
the largest Reshape stays at or below 72 MiB.  Chunks are joined by a Concat
with one `ConstantOfShape(0)` channel, then that channel is sliced off again;
this avoids the XE90 computed-chunk Concat-zero and large-Pad failures without
materializing full-size zero tensors.

When joining a large GroupNorm would itself exceed the DMA limit and the GN is
followed by SiLU + Conv, the join is eliminated altogether: each channel chunk
runs its own SiLU and partial Conv (with the matching input-channel weight
slice), partial outputs are summed, and the Conv bias is added exactly once.

Manual ReduceMean / pooling implementations are deliberately not used: large
spatial reductions on this device overflow or lose precision in fp16.  Every
initializer is private to one use (the device compiler mishandles shared ones).

The chunk fed to InstanceNormalization is reshaped to the exported flat
[1, groups, per_group*H*W] by default.  --gn-shape square|image feeds it a 4-D view of
the same memory instead (a square [1, groups, r, r] when per_group*H*W is a perfect
square, else the image-shaped [1, groups, per_group*H, W]).  The statistics are the
same, but the 4-D view makes the compiler keep the data in its 5-D layout and use the
5-D InstanceNorm kernel, which avoids two slow layout conversions per block.  Measured
on XE90 (2026-12-28): the full decoder runs 7% faster, while its output is slightly
less accurate (cos vs ORT 0.9997-0.9999 instead of 0.99996).  That trade-off is why
the flat shape stays the default.
Blocks that are split into several channel chunks keep the flat shape in every mode:
with a 4-D shape the compiler moved their chunk Concat into the 5-D layout and
the model failed at run time (concat_dcache_5d).

Usage:
  osor_groupnorm_rewrite.py input.onnx output.onnx [--gn-shape flat|square|image]
"""
import argparse
import copy
import os

import numpy as np
import onnx
from onnx import numpy_helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("output")
    ap.add_argument("--gn-shape", choices=("flat", "square", "image"), default="flat",
                    help="shape fed to InstanceNormalization per chunk: 'flat' (default) is "
                         "the exported [1, groups, per_group*H*W]; 'square' is "
                         "[1, groups, r, n/r] with r*r = n = per_group*H*W when n is a perfect "
                         "square (else the 'image' shape); 'image' is [1, groups, per_group*H, W]; "
                         "All are views of the same memory and give the same statistics, but the "
                         "4-D views make the compiler use its 5-D InstanceNorm kernel: faster on "
                         "XE90 and slightly less accurate (see the module docstring).")
    ap.add_argument("--gn-shape-min-hw", type=int, default=0,
                    help="use the 4-D view only for blocks whose H*W is at least this "
                         "(the 5-D InstanceNorm kernel it selects is faster but slightly less "
                         "accurate than the 4-D one; see the docs).")
    ap.add_argument("--chunk-mib", type=int, default=72,
                    help="channel-chunk budget per GroupNorm block, counted with 4 bytes per "
                         "element as the original rewrite did (the device tensors are fp16, so "
                         "72 means 36 MiB on the device). Larger chunks mean fewer Slice/Concat "
                         "kernels but more feature-map memory: on the XE90 decoder 96 ran about "
                         "1% faster and 144 failed at init (AllocateFeatureMapMemory).")
    args = ap.parse_args()

    model = onnx.load(args.model)
    graph = model.graph
    inferred = onnx.shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
    shapes = {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        tensor = value.type.tensor_type
        if tensor.HasField("shape"):
            shapes[value.name] = [d.dim_value if d.HasField("dim_value") else None for d in tensor.shape.dim]
    initializers = {init.name: init for init in graph.initializer}
    nodes = list(graph.node)
    replacements = []
    i = 0
    while i < len(nodes):
        # Reshape, InstanceNormalization, [identity Mul], Reshape, Mul, Add
        if i + 5 >= len(nodes) or nodes[i].op_type != "Reshape" or nodes[i + 1].op_type != "InstanceNormalization":
            i += 1
            continue
        first = nodes[i]
        inst = nodes[i + 1]
        cursor = i + 2
        if nodes[cursor].op_type == "Mul":
            # The X90 workaround inserts a scalar identity Mul between IN and
            # the second Reshape.  Verify it really is identity before dropping.
            mul = nodes[cursor]
            constants = [initializers[name] for name in mul.input if name in initializers]
            if len(constants) != 1 or int(np.prod(constants[0].dims)) != 1:
                i += 1
                continue
            value = numpy_helper.to_array(constants[0])
            if not np.allclose(value, 1.0):
                i += 1
                continue
            cursor += 1
        if cursor + 3 >= len(nodes):
            i += 1
            continue
        second, scale, bias = nodes[cursor], nodes[cursor + 1], nodes[cursor + 2]
        if second.op_type != "Reshape" or scale.op_type != "Mul" or bias.op_type != "Add":
            i += 1
            continue
        if second.input[0] not in {inst.output[0], nodes[i + 2].output[0] if i + 2 < cursor else inst.output[0]}:
            i += 1
            continue
        source_shape = shapes.get(first.input[0])
        grouped_shape = shapes.get(first.output[0])
        if not source_shape or len(source_shape) != 4 or not grouped_shape or len(grouped_shape) != 3:
            i += 1
            continue
        channels, height, width = source_shape[1:]
        groups = grouped_shape[1]
        if not all(isinstance(v, int) and v > 0 for v in (channels, height, width, groups)) or channels % groups:
            i += 1
            continue
        gamma_name = next((name for name in scale.input if name in initializers), None)
        beta_name = next((name for name in bias.input if name in initializers), None)
        if gamma_name is None or beta_name is None:
            i += 1
            continue
        gamma = numpy_helper.to_array(initializers[gamma_name]).astype(np.float32)
        beta = numpy_helper.to_array(initializers[beta_name]).astype(np.float32)
        if gamma.size != channels or beta.size != channels:
            i += 1
            continue
        epsilon = next((attr.f for attr in inst.attribute if attr.name == "epsilon"), 1e-5)
        end = cursor + 3
        destination = bias.output[0]
        partial_conv = None
        # A very large zero-channel Concat would itself exceed the DMA limit.
        # When this GN is followed by SiLU + Conv, consume that whole sequence
        # and sum per-channel partial convolutions instead of joining the GN.
        if (channels + 1) * height * width * 4 > 400 * 2**20 and end + 2 < len(nodes):
            sigmoid, silu, conv = nodes[end:end + 3]
            consumers = [node for node in nodes if destination in node.input]
            group = next((attr.i for attr in conv.attribute if attr.name == "group"), 1)
            if (
                sigmoid.op_type == "Sigmoid"
                and silu.op_type == "Mul"
                and conv.op_type == "Conv"
                and sigmoid.input[0] == destination
                and set(silu.input) == {destination, sigmoid.output[0]}
                and silu.output[0] == conv.input[0]
                and len(consumers) == 2
                and group == 1
                and conv.input[1] in initializers
            ):
                weight = numpy_helper.to_array(initializers[conv.input[1]]).astype(np.float32)
                conv_bias = None
                if len(conv.input) > 2 and conv.input[2] in initializers:
                    conv_bias = numpy_helper.to_array(initializers[conv.input[2]]).astype(np.float32)
                partial_conv = (conv, weight, conv_bias)
                destination = conv.output[0]
                end += 3
        replacements.append((i, end, first.input[0], destination, channels, height, width, groups, gamma, beta, epsilon, partial_conv))
        i = end

    if not replacements:
        raise RuntimeError("no GroupNorm blocks matched")

    new_nodes = []
    new_initializers = []
    index = 0
    for rewrite_index, (start, end, source, destination, channels, height, width, groups, gamma, beta, epsilon, partial_conv) in enumerate(replacements):
        while index < start:
            new_nodes.append(nodes[index])
            index += 1
        prefix = f"gnr{rewrite_index}"
        per_group = channels // groups
        max_chunk = max(per_group, (args.chunk_mib * 2**20 // (height * width * 4) // per_group) * per_group)
        chunk_channels = min(channels, max_chunk)
        chunk_starts = list(range(0, channels, chunk_channels))
        tiled = len(chunk_starts) > 1

        def init_f32(name, array):
            full_name = f"{prefix}_{name}"
            new_initializers.append(numpy_helper.from_array(np.asarray(array, dtype=np.float32), full_name))
            return full_name

        def init_i64(name, values):
            full_name = f"{prefix}_{name}"
            new_initializers.append(numpy_helper.from_array(np.asarray(values, dtype=np.int64), full_name))
            return full_name

        chunks = []
        for chunk_index, c0 in enumerate(chunk_starts):
            c1 = min(c0 + chunk_channels, channels)
            cc = c1 - c0
            ng = cc // per_group
            tag = f"{prefix}_c{chunk_index}"
            source_chunk = source
            if tiled:
                start_init = init_i64(f"start_{chunk_index}", [c0])
                end_init = init_i64(f"end_{chunk_index}", [c1])
                axis_init = init_i64(f"axis_{chunk_index}", [1])
                source_chunk = f"{tag}_slice"
                new_nodes.append(onnx.helper.make_node("Slice", [source, start_init, end_init, axis_init], [source_chunk], name=f"{tag}_slice"))
            # The chunk is channel-major NCHW, so group g / channel j / pixel (y, x) sits at
            # linear index (g, j*H*W + y*W + x): every shape below is a plain view of it.
            # Tiled blocks keep the flat shape: with a 4-D shape the compiler moved their
            # chunk Concat into the 5-D layout and the run failed (concat_dcache_5d, XE90).
            n = per_group * height * width
            root = int(round(n ** 0.5))
            view = None
            if args.gn_shape == "square" and root * root == n:
                view = [1, ng, root, root]
            elif args.gn_shape in ("square", "image"):
                view = [1, ng, per_group * height, width]
            if view is not None and not tiled and height * width >= args.gn_shape_min_hw:
                shape_in = init_i64(f"shape_in_{chunk_index}", view)
            else:
                shape_in = init_i64(f"shape_in_{chunk_index}", [1, ng, per_group * height * width])
            shape_out = init_i64(f"shape_out_{chunk_index}", [1, cc, height, width])
            in_gamma = init_f32(f"in_gamma_{chunk_index}", np.ones(ng, dtype=np.float32))
            in_beta = init_f32(f"in_beta_{chunk_index}", np.zeros(ng, dtype=np.float32))
            gamma_init = init_f32(f"gamma_{chunk_index}", gamma[c0:c1].reshape(cc, 1, 1))
            beta_init = init_f32(f"beta_{chunk_index}", beta[c0:c1].reshape(cc, 1, 1))
            new_nodes.extend([
                onnx.helper.make_node("Reshape", [source_chunk, shape_in], [f"{tag}_r1"], name=f"{tag}_reshape1"),
                onnx.helper.make_node("InstanceNormalization", [f"{tag}_r1", in_gamma, in_beta], [f"{tag}_norm"], epsilon=epsilon, name=f"{tag}_in"),
                onnx.helper.make_node("Reshape", [f"{tag}_norm", shape_out], [f"{tag}_r2"], name=f"{tag}_reshape2"),
                onnx.helper.make_node("Mul", [f"{tag}_r2", gamma_init], [f"{tag}_scaled"], name=f"{tag}_gamma"),
            ])
            chunk_output = f"{tag}_chunk" if tiled or partial_conv else destination
            new_nodes.append(onnx.helper.make_node("Add", [f"{tag}_scaled", beta_init], [chunk_output], name=f"{tag}_beta"))
            if partial_conv:
                conv, weight, conv_bias = partial_conv
                sigmoid_name = f"{tag}_sigmoid"
                silu_name = f"{tag}_silu"
                new_nodes.append(onnx.helper.make_node("Sigmoid", [chunk_output], [sigmoid_name], name=f"{tag}_sigmoid"))
                new_nodes.append(onnx.helper.make_node("Mul", [chunk_output, sigmoid_name], [silu_name], name=f"{tag}_silu"))
                weight_name = init_f32(f"conv_weight_{chunk_index}", weight[:, c0:c1].copy())
                partial_name = f"{tag}_partial"
                partial_node = copy.deepcopy(conv)
                partial_node.input[:] = [silu_name, weight_name]
                partial_node.output[:] = [partial_name]
                partial_node.name = f"{tag}_conv"
                new_nodes.append(partial_node)
                chunks.append(partial_name)
                continue
            if not tiled:
                continue
            chunks.append(chunk_output)
        if partial_conv:
            conv, weight, conv_bias = partial_conv
            total = chunks[0]
            for sum_index, other in enumerate(chunks[1:], 1):
                is_last = sum_index == len(chunks) - 1
                output = f"{prefix}_sum" if is_last and conv_bias is not None else (destination if is_last else f"{prefix}_sum_{sum_index}")
                new_nodes.append(onnx.helper.make_node("Add", [total, other], [output], name=f"{prefix}_sum_{sum_index}"))
                total = output
            if conv_bias is not None:
                bias_init = init_f32("conv_bias_value", conv_bias.reshape(-1, 1, 1))
                new_nodes.append(onnx.helper.make_node("Add", [total, bias_init], [destination], name=f"{prefix}_conv_bias"))
        elif tiled:
            zero_shape = init_i64("zero_shape", [1, 1, height, width])
            zero_value = numpy_helper.from_array(np.array([0.0], dtype=np.float32), f"{prefix}_zero_value")
            new_nodes.append(onnx.helper.make_node("ConstantOfShape", [zero_shape], [f"{prefix}_zero"], value=zero_value, name=f"{prefix}_zero"))
            new_nodes.append(onnx.helper.make_node("Concat", [f"{prefix}_zero"] + chunks, [f"{prefix}_joined"], axis=1, name=f"{prefix}_concat"))
            out_start = init_i64("out_start", [1])
            out_end = init_i64("out_end", [channels + 1])
            out_axis = init_i64("out_axis", [1])
            new_nodes.append(onnx.helper.make_node("Slice", [f"{prefix}_joined", out_start, out_end, out_axis], [destination], name=f"{prefix}_out"))
        index = end

    new_nodes.extend(nodes[index:])
    # Keep original initializers not consumed by removed nodes; unused ones are
    # harmless but removing them keeps the file smaller and avoids stale names.
    consumed = {name for node in new_nodes for name in node.input}
    kept_initializers = [init for init in graph.initializer if init.name in consumed]
    del graph.node[:]
    graph.node.extend(new_nodes)
    del graph.initializer[:]
    graph.initializer.extend(kept_initializers + new_initializers)
    del graph.value_info[:]
    onnx.save(model, args.output)
    partial_count = sum(item[-1] is not None for item in replacements)
    print(f"rewrote {len(replacements)} GroupNorm blocks ({partial_count} with partial Conv): {len(nodes)} -> {len(new_nodes)} nodes")
    print(f"wrote {args.output} ({os.path.getsize(args.output) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
