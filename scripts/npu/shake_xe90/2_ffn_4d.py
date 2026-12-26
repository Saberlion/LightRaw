"""Shake Reduction (FFTformer) for the NPU, step 2: FFN windowing in 4-D.

Each FFN block cuts the feature map into 8x8 windows with 5-D Reshapes and a
5-D Transpose ([C, H/8, 8, W/8, 8] -> [C, H/8, W/8, 8, 8]). On XE90 every
Reshape with a 5-D operand is pushed to the host, and with more than nine such
breaks the whole model is rolled back to the CPU. This script expresses the
same windowing with 4-D tensors only:

  [1, C, H, W] -> [C, H/8, 8, W] -> Transpose(0,1,3,2) -> [C, H/8, W, 8] -> [C, H/8, W/8, 64]

The 64-vector of a window then lists its positions row-major in the opposite
order (window-column major) compared with the original layout. The FFN's two
constant matrices absorb that permutation (Q is the 64x64 swap):
fwd' = Q^T fwd, inv' = inv Q. The inverse windowing at the end of the block is
rewritten the same way.

usage: 2_ffn_4d.py <in.onnx> <out.onnx>   (in: output of 1_fix.py)"""
import collections
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
model = onnx.load(src)
inferred = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
shapes = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
          for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
nodes = list(model.graph.node)
by_out = {o: n for n in nodes for o in n.output}
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        cons[i].append(n)
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
drop, new_nodes, new_inits = set(), [], []
stats = collections.Counter()

# 64x64 permutation: original position p' = ih*8+iw, new position p = iw*8+ih
Q = np.zeros((64, 64), np.float64)
for p in range(64):  # new position p = iw*8+ih holds original position ih*8+iw
    a, b = divmod(p, 8)
    Q[b * 8 + a, p] = 1.0
Qt = Q.T


def add_init(name, array, dtype=np.float32):
    new_inits.append(numpy_helper.from_array(np.ascontiguousarray(array, dtype), name))


def reshape_node(src_name, out_name, shape, name):
    sname = name + "_shape"
    add_init(sname, np.array(shape, np.int64), np.int64)
    return onnx.helper.make_node("Reshape", [src_name, sname], [out_name], name=name)


blocks = sorted({n.name[: n.name.index("/ffn/")] for n in nodes if "/ffn/" in n.name and n.name.endswith("_scalar")})
for block in blocks:
    prefix = block + "/ffn/"
    # ---- forward windowing: from the project_in output to the [C, HW', 64] tensor ----
    first = by_out.get(prefix + "Reshape_output_0")
    mid = by_out.get(prefix + "Reshape_2_output_0")  # [C, a*b, 64]
    if first is None or mid is None or mid.input[0] != prefix + "Reshape_1_output_0":
        stats["skip_forward"] += 1
        continue
    conv_out = first.input[0]
    x_shape = shapes.get(conv_out) or []
    c5 = shapes.get(prefix + "Reshape_output_0") or []
    x_shape = list(x_shape)
    if len(x_shape) == 4 and not isinstance(x_shape[0], int):
        x_shape[0] = 1  # the 5-D reshape merges the batch into the channel axis, so it is 1
    if len(x_shape) != 4 or len(c5) != 5 or any(not isinstance(d, int) for d in x_shape + c5):
        stats["skip_forward"] += 1
        continue
    c, a, w8, b, _ = c5
    window_col_major = True
    chain = [
        reshape_node(conv_out, prefix + "w4_a", [c, a, w8, x_shape[3]], prefix + "w4_a_n"),
        onnx.helper.make_node("Transpose", [prefix + "w4_a"], [prefix + "w4_b"], perm=[0, 1, 3, 2], name=prefix + "w4_b_n"),
        reshape_node(prefix + "w4_b", mid.output[0], [c, a * b, 64], prefix + "w4_c_n"),
    ]
    forward_nodes = [n for n in nodes if n.name.startswith(prefix + "Reshape") and n.name[len(prefix):] in ("Reshape", "Reshape_1", "Reshape_2")] + \
                    [n for n in nodes if n.name.startswith(prefix + "Transpose") and "_fd" in n.name and not n.name.startswith(prefix + "Transpose_1")]
    drop.update(n.name for n in forward_nodes)
    new_nodes.extend(chain)
    stats["forward"] += 1
    # ---- inverse windowing: from the [C, a*b, 64] tensor back to [1, C, H, W] ----
    last = by_out.get(prefix + "Reshape_5_output_0")
    r3 = by_out.get(prefix + "Reshape_3_output_0")
    if last is None or r3 is None:
        stats["skip_inverse"] += 1
        continue
    inv_in = r3.input[0]
    back = [
        reshape_node(inv_in, prefix + "w4_d", [c, a, x_shape[3], w8], prefix + "w4_d_n"),
        onnx.helper.make_node("Transpose", [prefix + "w4_d"], [prefix + "w4_e"], perm=[0, 1, 3, 2], name=prefix + "w4_e_n"),
        reshape_node(prefix + "w4_e", last.output[0], x_shape, prefix + "w4_f_n"),
    ]
    inverse_nodes = [n for n in nodes if n.name.startswith(prefix + "Reshape") and n.name[len(prefix):] in ("Reshape_3", "Reshape_4", "Reshape_5")] + \
                    [n for n in nodes if n.name.startswith(prefix + "Transpose_1") and "_fd" in n.name]
    drop.update(n.name for n in inverse_nodes)
    new_nodes.extend(back)
    stats["inverse"] += 1
    # ---- absorb the position permutation into the FFN constants ----
    mm1 = by_out.get(prefix + "Mul_1_t1")
    mm2 = by_out.get(prefix + "Mul_1_t3")
    if mm1 is None or mm2 is None:
        stats["skip_ffn"] += 1
        continue
    def const_of(name):
        while name not in inits and by_out.get(name) is not None and by_out[name].op_type == "Identity":
            name = by_out[name].input[0]
        return inits.get(name)

    fwd = const_of(mm1.input[1])
    inv = const_of(mm2.input[1])
    if fwd is None or inv is None:
        stats["skip_ffn"] += 1
        continue
    add_init(prefix + "fwd_perm", Qt @ fwd.astype(np.float64))
    add_init(prefix + "inv_perm", inv.astype(np.float64) @ Q)
    mm1.input[1] = prefix + "fwd_perm"
    mm2.input[1] = prefix + "inv_perm"
    stats["ffn_perm"] += 1

kept = [n for n in nodes if n.name not in drop]
pending = kept + new_nodes
order, produced = [], {i.name for i in list(model.graph.initializer) + new_inits} | {i.name for i in model.graph.input}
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
graph = onnx.helper.make_graph(order, model.graph.name, list(model.graph.input), list(model.graph.output),
                               initializer=[i for i in list(model.graph.initializer) + new_inits if i.name in produced])
out = onnx.helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-shake-4d")
onnx.checker.check_model(out)
onnx.save(out, dst)
ranks = collections.Counter(len(shapes.get(n.input[0], [])) for n in order if n.op_type == "Reshape")
print("rewrites:", dict(stats), "nodes", len(nodes), "->", len(order))

import onnxruntime as ort  # noqa: E402
ort.set_default_logger_severity(3)
x = np.fromfile(sys.argv[3] + "/input.bin", np.float32).reshape(1, 3, 384, 384) if len(sys.argv) > 3 else np.random.default_rng(0).uniform(-2, 2, (1, 3, 384, 384)).astype(np.float32)
new = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
o = new.run(None, {new.get_inputs()[0].name: x})[0].astype(np.float64).ravel()
if len(sys.argv) > 3:
    r = np.fromfile(sys.argv[3] + "/golden_0.bin", np.float32).astype(np.float64)
    print("vs original golden: cos %.8f maxdiff %.6f" % (float(r @ o / (np.linalg.norm(r) * np.linalg.norm(o))), float(np.abs(r - o).max())))
