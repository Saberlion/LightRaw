"""Micro tests for the decoder box arithmetic (Div_9 / Sub_7 forms).
usage: div_micro.py <out_dir>  -- writes dv_* / sb_* models, inputs and gold."""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
rng = np.random.default_rng(0)
f = TensorProto.FLOAT
X = rng.uniform(0.5, 20.0, size=(200, 1, 1)).astype(np.float32)      # dividend [200,1,1]
C = rng.uniform(0.1, 10.0, size=(128,)).astype(np.float32)          # divisor [128]
Xt = np.broadcast_to(X, (200, 1, 128)).astype(np.float32)
Ct = np.broadcast_to(C, (200, 1, 128)).astype(np.float32)
X.tofile(out + "/dv_x.bin"); C.tofile(out + "/dv_c.bin"); Xt.tofile(out + "/dv_xt.bin"); Ct.tofile(out + "/dv_ct.bin")
(Xt / Ct).tofile(out + "/dv_gold.bin")
S = rng.uniform(-50.0, 50.0, size=(1, 72, 1)).astype(np.float32)     # anchors [1,72,1]
Y = rng.uniform(-0.5, 0.5, size=(200, 1, 2)).astype(np.float32)      # boxes [200,1,2]
St = np.broadcast_to(S, (200, 72, 2)).astype(np.float32)
Yt = np.broadcast_to(Y, (200, 72, 2)).astype(np.float32)
S.tofile(out + "/sb_s.bin"); Y.tofile(out + "/sb_y.bin"); St.tofile(out + "/sb_st.bin"); Yt.tofile(out + "/sb_yt.bin")
(St - Yt).tofile(out + "/sb_gold.bin")


def save(name, nodes, inputs, inits, out_shape):
    g = helper.make_graph(nodes, name, inputs, [helper.make_tensor_value_info("out", f, out_shape)], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="lightraw-micro")
    onnx.checker.check_model(m)
    onnx.save(m, out + "/" + name + ".onnx")


i64 = lambda a, n: numpy_helper.from_array(np.array(a, np.int64), n)  # noqa: E731
f32 = lambda a, n: numpy_helper.from_array(np.ascontiguousarray(a, np.float32), n)  # noqa: E731
# dv_a: both operands are runtime inputs, already the same shape
save("dv_a", [helper.make_node("Div", ["a", "c"], ["out"])], [helper.make_tensor_value_info("a", f, [200, 1, 128]), helper.make_tensor_value_info("c", f, [200, 1, 128])], [], [200, 1, 128])
# dv_b: dividend input, pre-broadcast constant divisor
save("dv_b", [helper.make_node("Div", ["a", "c"], ["out"])], [helper.make_tensor_value_info("a", f, [200, 1, 128])], [f32(Ct, "c")], [200, 1, 128])
# dv_c: the compiled form: Tile(x) / Tile(Reshape(c))
save(
    "dv_c",
    [
        helper.make_node("Tile", ["x", "rx"], ["xt"]),
        helper.make_node("Reshape", ["c", "rc"], ["cr"]),
        helper.make_node("Tile", ["cr", "rct"], ["ct"]),
        helper.make_node("Div", ["xt", "ct"], ["out"]),
    ],
    [helper.make_tensor_value_info("x", f, [200, 1, 1])],
    [i64([1, 1, 128], "rx"), f32(C, "c"), i64([1, 1, 128], "rc"), i64([200, 1, 1], "rct")],
    [200, 1, 128],
)
# dv_d: like dv_a but the divisor is a plain [128]-shaped runtime input (original broadcast)
save("dv_d", [helper.make_node("Div", ["x", "c"], ["out"])], [helper.make_tensor_value_info("x", f, [200, 1, 1]), helper.make_tensor_value_info("c", f, [128])], [], [200, 1, 128])
# sb_a: both operands runtime inputs of the same shape
save("sb_a", [helper.make_node("Sub", ["s", "y"], ["out"])], [helper.make_tensor_value_info("s", f, [200, 72, 2]), helper.make_tensor_value_info("y", f, [200, 72, 2])], [], [200, 72, 2])
# sb_b: pre-broadcast constant minuend, dividend input already tiled
save("sb_b", [helper.make_node("Sub", ["s", "y"], ["out"])], [helper.make_tensor_value_info("y", f, [200, 72, 2])], [f32(St, "s")], [200, 72, 2])
# sb_c: the compiled form: Tile(Reshape(const)) - Tile(y)
save(
    "sb_c",
    [
        helper.make_node("Reshape", ["s", "rs"], ["sr"]),
        helper.make_node("Tile", ["sr", "rst"], ["st"]),
        helper.make_node("Tile", ["y", "ryt"], ["yt"]),
        helper.make_node("Sub", ["st", "yt"], ["out"]),
    ],
    [helper.make_tensor_value_info("y", f, [200, 1, 2])],
    [f32(S, "s"), i64([1, 72, 1], "rs"), i64([200, 1, 1], "rst"), i64([1, 72, 1], "ryt")],
    [200, 72, 2],
)
print("wrote div/sub micro models to", out)
