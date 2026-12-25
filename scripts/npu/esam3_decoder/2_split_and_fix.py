"""Build the two-stage ESAM3 decoder for the Kirin X90 NPU.

Input : the simplified decoder (onnxsim, static shapes).
Output: esam3_dec_geo.onnx  - the geometry part, run on the CPU with ORT.
        esam3_dec_tf.onnx   - the transformer part for the NPU, with the three
                              device-proven fixes of
                              docs/npu/ESAM3_DECODER_CANN92.md Round 65:
                              1. the four output Gathers use index 5, not -1
                                 (the device Gather reads -1 as +1);
                              2. the mask Einsum becomes a MatMul whose [256,
                                 82944] operand is split in two halves (the
                                 device MatMul is wrong above ~41k columns);
                              3. Concat with a constant zero row becomes
                                 Concat(Slice(x, 0:1) * 0, x): the device
                                 mis-computes a Concat that has a zero
                                 constant as input.

usage: esam3dec_build.py <dec_sim.onnx> <out_dir>
"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.setrecursionlimit(200000)

src, out_dir = sys.argv[1], sys.argv[2]
model = onnx.shape_inference.infer_shapes(onnx.load(src))
g = model.graph
nodes = list(g.node)
value_info = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}
by_out = {o: n for n in nodes for o in n.output}
graph_inputs = [i.name for i in g.input]
graph_outputs = [o.name for o in g.output]


def shape_of(name):
    v = value_info.get(name)
    if v is None:
        return None
    return [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]


# ---- cut: the geometry part is everything that feeds /geometry_encoder/ ----
cpu = set()
stack = [n for n in nodes if n.name.startswith("/geometry_encoder/")]
while stack:
    n = stack.pop()
    if n.name in cpu:
        continue
    cpu.add(n.name)
    for i in n.input:
        p = by_out.get(i)
        if p is not None and p.name not in cpu:
            stack.append(p)

geo_nodes = [n for n in nodes if n.name in cpu]
tf_nodes = [n for n in nodes if n.name not in cpu]
geo_outs = {o for n in geo_nodes for o in n.output}
boundary = list(dict.fromkeys(i for n in tf_nodes for i in n.input if i in geo_outs))
tf_inputs = [i for i in graph_inputs if any(i in n.input for n in tf_nodes)] + boundary
print("geometry nodes", len(geo_nodes), "| transformer nodes", len(tf_nodes))
print("boundary (geometry -> transformer):", boundary)
print("transformer inputs:", tf_inputs)

counter = collections.Counter()


def fresh(prefix):
    counter[prefix] += 1
    return "/npu_fix/%s_%d" % (prefix, counter[prefix])


def init(name, array, dtype=np.int64):
    return numpy_helper.from_array(np.ascontiguousarray(np.array(array, dtype=dtype)), name)


inits = {i.name: i for i in g.initializer}
const_tensors = {}
for n in tf_nodes:
    if n.op_type == "Constant":
        for a in n.attribute:
            if a.name == "value":
                const_tensors[n.output[0]] = a


def const_of(name):
    if name in inits:
        return numpy_helper.to_array(inits[name])
    if name in const_tensors:
        return numpy_helper.to_array(const_tensors[name].t)
    return None


def set_const(name, arr):
    if name in inits:
        inits[name].CopyFrom(init(name, arr, arr.dtype))
    else:
        const_tensors[name].t.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(arr)))


# ---- fix 1: Gather index -1 -> 5 on the output Gathers ----
fix1 = 0
for n in tf_nodes:
    if n.op_type != "Gather":
        continue
    arr = const_of(n.input[1])
    if arr is not None and arr.size == 1 and int(arr.reshape(-1)[0]) == -1:
        arr = arr.copy()
        arr.reshape(-1)[0] = 5
        set_const(n.input[1], arr)
        fix1 += 1
print("fix1 (Gather -1 -> 5):", fix1)

# ---- fix 2: Einsum bqc,bchw->bqhw -> MatMul over two halves of the mask ----
fix2 = 0
new_inits = []
rebuilt = []
for n in tf_nodes:
    if n.op_type != "Einsum":
        rebuilt.append(n)
        continue
    q, mask = n.input
    out = n.output[0]
    b, c, h, w = shape_of(mask)
    nq = shape_of(q)[1]
    assert h % 2 == 0, h
    split, half = h // 2, (h * w) // 2
    nm = {k: fresh(k) for k in ("st0", "en0", "st1", "en1", "ax", "shp_half", "shp_out")}
    s_top, s_bot = fresh("mask_top"), fresh("mask_bottom")
    r_top, r_bot = fresh("mask_top_2d"), fresh("mask_bottom_2d")
    m_top, m_bot = fresh("mm_top"), fresh("mm_bottom")
    cat = fresh("mm_cat")
    rebuilt += [
        helper.make_node("Slice", [mask, nm["st0"], nm["en0"], nm["ax"]], [s_top], name=fresh("slice")),
        helper.make_node("Slice", [mask, nm["st1"], nm["en1"], nm["ax"]], [s_bot], name=fresh("slice")),
        helper.make_node("Reshape", [s_top, nm["shp_half"]], [r_top], name=fresh("reshape")),
        helper.make_node("Reshape", [s_bot, nm["shp_half"]], [r_bot], name=fresh("reshape")),
        helper.make_node("MatMul", [q, r_top], [m_top], name=fresh("matmul")),
        helper.make_node("MatMul", [q, r_bot], [m_bot], name=fresh("matmul")),
        helper.make_node("Concat", [m_top, m_bot], [cat], axis=2, name=fresh("concat")),
        helper.make_node("Reshape", [cat, nm["shp_out"]], [out], name=fresh("reshape")),
    ]
    new_inits += [
        init(nm["st0"], [0]),
        init(nm["en0"], [split]),
        init(nm["ax"], [2]),
        init(nm["st1"], [split]),
        init(nm["en1"], [h]),
        init(nm["shp_half"], [b, c, half]),
        init(nm["shp_out"], [b, nq, h, w]),
    ]
    fix2 += 1
tf_nodes = rebuilt
print("fix2 (Einsum -> split MatMul):", fix2)

# ---- fix 3: Concat(zeros, x) -> Concat(Slice(x, 0:1) * 0, x) ----
fix3 = 0
for n in list(tf_nodes):
    if n.op_type != "Concat" or len(n.input) != 2:
        continue
    axis = next(a.i for a in n.attribute if a.name == "axis")
    for k, name in enumerate(n.input):
        arr = const_of(name)
        if arr is None or arr.size == 0 or arr.astype(bool).any():
            continue
        x = n.input[1 - k]
        nm = {key: fresh(key) for key in ("st", "en", "ax", "zero")}
        sname, mname = fresh("zero_slice"), fresh("zero_mul")
        block = [
            helper.make_node("Slice", [x, nm["st"], nm["en"], nm["ax"]], [sname], name=fresh("zero_slice_node")),
            helper.make_node("Mul", [sname, nm["zero"]], [mname], name=fresh("zero_mul_node")),
        ]
        new_inits += [
            init(nm["st"], [0]),
            init(nm["en"], [1]),
            init(nm["ax"], [axis]),
            init(nm["zero"], 0.0, np.float32),
        ]
        pos = tf_nodes.index(n)
        tf_nodes[pos:pos] = block
        n.input[k] = mname
        fix3 += 1
        break
print("fix3 (zero Concat -> dynamic zero):", fix3)

# ---- fix 4: control-flow helpers the OMG IR verifier rejects ----
# (docs/npu/ESAM3_DECODER_CANN92.md section 2, rows 5 and 8)
#   a. `Greater(mask, y)` on the 0/1 masks (language_padding) is rewritten as
#      `Equal(mask, 1)`: the device greater_pass rejects a one-element weight.
#   b. a Gather with index [0] over a BOOL tensor is an Identity; GatherV2D
#      does not accept BOOL data.
#   c. Sign(x) in the box decode becomes x / (|x| + eps), which the NPUCL
#      store supports where Sign is not.
fix4 = [0, 0, 0]
BOOL_OPS = {"Greater", "GreaterOrEqual", "Equal", "Not", "And", "Or", "Less"}
rebuilt = []
for n in tf_nodes:
    if n.op_type == "Greater":
        arr = const_of(n.input[1])
        one = fresh("one")
        new_inits.append(init(one, 1, arr.dtype))
        rebuilt.append(helper.make_node("Equal", [n.input[0], one], list(n.output), name=n.name + "_eq"))
        fix4[0] += 1
        continue
    if n.op_type == "Gather":
        producer = by_out.get(n.input[0])
        arr = const_of(n.input[1])
        if producer is not None and producer.op_type in BOOL_OPS and arr is not None and arr.tolist() == [0]:
            rebuilt.append(helper.make_node("Identity", [n.input[0]], list(n.output), name=n.name + "_id"))
            fix4[1] += 1
            continue
    if n.op_type == "Sign":
        # sign(x) == max(min(x * 1e30, 1), -1) exactly in float32 for every
        # finite x (|x| >= 1e-29 gives +/-1, x == 0 gives 0). Mul/Min/Max are
        # plain broadcast arithmetic in the NPUCL store; Sign is not, and Clip
        # cannot be used (ORT demands scalar bounds, the device demands
        # full-rank ones).
        x = n.input[0]
        big, lo, hi = fresh("big"), fresh("lo"), fresh("hi")
        mname, tname = fresh("sign_mul"), fresh("sign_min")
        new_inits += [
            init(big, 1e30, np.float32),
            init(lo, -1.0, np.float32),
            init(hi, 1.0, np.float32),
        ]
        rebuilt += [
            helper.make_node("Mul", [x, big], [mname], name=fresh("sign_mul_node")),
            helper.make_node("Min", [mname, hi], [tname], name=fresh("sign_min_node")),
            helper.make_node("Max", [tname, lo], list(n.output), name=fresh("sign_max_node")),
        ]
        fix4[2] += 1
        continue
    rebuilt.append(n)
tf_nodes = rebuilt
print("fix4 (Greater->Equal, bool Gather->Identity, Sign->Max(Min(x*1e30))):", fix4)


# ---- assemble ----
def make_graph(name, nds, inputs, outputs):
    used = {i for n in nds for i in n.input}
    kept = [i for i in list(g.initializer) + new_inits if i.name in used]
    graph = helper.make_graph(
        nds,
        name,
        [value_info[i] for i in inputs],
        [value_info[o] for o in outputs],
        initializer=kept,
    )
    return helper.make_model(graph, opset_imports=list(model.opset_import), producer_name="lightraw-esam3-decoder-split")


geo_uses = {i for n in geo_nodes for i in n.input}
geo_inputs = [i for i in graph_inputs if i in geo_uses]
geo = make_graph("esam3_decoder_geometry", geo_nodes, geo_inputs, boundary)
tf = make_graph("esam3_decoder_transformer", tf_nodes, tf_inputs, graph_outputs)
for m in (geo, tf):
    onnx.checker.check_model(m)
onnx.save(geo, out_dir + "/esam3_dec_geo.onnx")
onnx.save(tf, out_dir + "/esam3_dec_tf.onnx")
print(
    "saved esam3_dec_geo.onnx (in %d, out %d) and esam3_dec_tf.onnx (in %d, out %d, nodes %d)"
    % (len(geo_inputs), len(boundary), len(tf_inputs), len(graph_outputs), len(tf_nodes))
)
