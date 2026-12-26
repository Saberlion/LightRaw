"""Split the float SAM ViT-b encoder into a few segments at block boundaries.

The whole graph needs 2.44 GB of intermediate memory on XE90, above the
device's ~1.37 GB limit, so it crashes. The 29-piece chain fits but pays a
load/unload for every piece (~7.2 s per run). This splits the 12 transformer
blocks into equal groups so that only a few models are loaded per run.

usage: 2_split.py <sam_float.onnx> <out_dir> <blocks_per_segment>
Writes <out_dir>/seg_<i>.onnx and <out_dir>/chain.txt (one file name per line,
in execution order)."""
import os
import sys

import onnx
from onnx import shape_inference, utils

src, out_dir, per_segment = sys.argv[1], sys.argv[2], int(sys.argv[3])
model = onnx.load(src)
model = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
nodes = list(model.graph.node)
by_out = {o: n for n in nodes for o in n.output}
block_count = 1 + max(int(n.name.split("/blocks.")[1].split("/")[0]) for n in nodes if "/blocks." in n.name and n.name.split("/blocks.")[1].split("/")[0].isdigit())
boundaries = []
first = per_segment
while first < block_count:
    # the input of the first normalization of block `first` is block first-1's output
    norm = next(n for n in nodes if n.name.startswith("/image_encoder/blocks.%d/norm1/" % first))
    boundaries.append(norm.input[0])
    first += per_segment
outputs = list(model.graph.output)
names = boundaries + [outputs[0].name]
os.makedirs(out_dir, exist_ok=True)
chain = []
for index in range(len(names)):
    # each segment consumes the previous boundary and produces the next one
    in_names = [model.graph.input[0].name] if index == 0 else [names[index - 1]]
    dst = os.path.join(out_dir, "seg_%d.onnx" % index)
    onnx.utils.extract_model(src, dst, in_names, [names[index]], check_model=False)
    seg = onnx.load(dst)
    onnx.checker.check_model(seg)
    onnx.save(seg, dst)
    chain.append(os.path.basename(dst))
    print("segment %d: nodes %d, inputs %s, outputs %s" % (index, len(seg.graph.node), [i.name[-40:] for i in seg.graph.input], [o.name[-40:] for o in seg.graph.output]))
with open(os.path.join(out_dir, "chain.txt"), "w") as handle:
    handle.write("\n".join(chain) + "\n")
print("blocks:", block_count, "segments:", len(chain))
