"""Isolate one spectral transform: original chain vs rewrite vs numpy.
usage: transform_test.py <static.onnx> <rewritten.onnx> [entry-node-name]"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

static, rewritten = sys.argv[1], sys.argv[2]
entry_name = sys.argv[3] if len(sys.argv) > 3 else "node_matmul"


def sub_model(path, out_prefix_hint):
    """Extract the transform as its own model: from the input X of the entry MatMul to Y."""
    m = onnx.load(path)
    entry = next(n for n in m.graph.node if n.name == ("ffc_" + entry_name + "_rr" if path == rewritten else entry_name))
    x = entry.input[0]
    if path == static:
        # Y = the Transpose output that feeds the residual Add with x
        cons = {}
        for n in m.graph.node:
            for i in n.input:
                cons.setdefault(i, []).append(n)
        last = [n for n in m.graph.node if n.op_type == "Transpose" and any(c.op_type == "Add" and x in c.input for c in cons[n.output[0]])]
        y = last[0].output[0]
    else:
        y = next(n for n in m.graph.node if n.name == "ffc_" + entry_name + "_y").output[0]
    tmp = path + ".part.onnx"
    onnx.utils.extract_model(path, tmp, [x], [y], check_model=False)
    part = onnx.load(tmp)
    part.graph.input[0].name = "x"
    for n in part.graph.node:
        for k, i in enumerate(n.input):
            if i == x:
                n.input[k] = "x"
    return part


def run(model, x):
    ort.set_default_logger_severity(3)
    s = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return s.run(None, {"x": x})[0]


rng = np.random.default_rng(3)
x = rng.normal(0, 1, (1, 192, 96, 96)).astype(np.float32)
a = run(sub_model(static, "s"), x)
b = run(sub_model(rewritten, "r"), x)
print("original vs rewrite: cos %.6f maxdiff %.4f" % (float(a.ravel() @ b.ravel() / (np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel()))), float(np.abs(a - b).max())))
np.save("/tmp/orig_out.npy", a)

# numpy reference of the original math, constants straight from the static model
m = onnx.load(static)
inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
C, H, W, F, s = 192, 96, 96, 49, np.sqrt(96)
cos, sin = inits["cos"].astype(np.float64), inits["sin"].astype(np.float64)
view_4, sin_1, view_6 = inits["view_4"].astype(np.float64), inits["sin_1"].astype(np.float64), inits["view_6"].astype(np.float64)
X = x.astype(np.float64)[0]  # [C,H,W]
Rr = np.einsum("chw,wf->chf", X, cos) / s
Ri = np.einsum("chw,wf->chf", X, sin) / s
A = (np.einsum("hk,ckf->chf", view_4, Rr) - np.einsum("hk,ckf->chf", sin_1, Ri)) / s
B = (np.einsum("hk,ckf->chf", sin_1, Rr) + np.einsum("hk,ckf->chf", view_4, Ri)) / s
stack = np.stack([A, B], axis=-1)          # [C,H,F,2]
conv_in = stack.transpose(0, 3, 1, 2).reshape(2 * C, H, F)  # channel 2c + j
conv = next(n for n in m.graph.node if n.op_type == "Conv" and n.name == "node_Conv_9611")
Wc, bc = inits[conv.input[1]].astype(np.float64), inits[conv.input[2]].astype(np.float64)
out = np.einsum("ok,khf->ohf", Wc[:, :, 0, 0], conv_in) + bc[:, None, None]
out = np.maximum(out, 0)
P = out[0::2]  # channel 2c
Q = out[1::2]
E = (np.einsum("hk,ckf->chf", view_6, P) - np.einsum("hk,ckf->chf", view_4, Q)) / s
D = (np.einsum("hk,ckf->chf", view_6, P) + np.einsum("hk,ckf->chf", view_4, Q)) / s


def cat(v):
    return np.concatenate([v, v[:, :, 1:-1][:, :, ::-1]], axis=-1)


Y = (np.einsum("wk,chk->chw", view_4, cat(E)) - np.einsum("wk,chk->chw", view_6, cat(D))) / s
print("original vs numpy: cos %.6f maxdiff %.4f" % (float(a.ravel() @ Y.ravel() / (np.linalg.norm(a.ravel()) * np.linalg.norm(Y.ravel()))), float(np.abs(a - Y).max())))
print("rewrite vs numpy:  cos %.6f maxdiff %.4f" % (float(b.ravel() @ Y.ravel() / (np.linalg.norm(b.ravel()) * np.linalg.norm(Y.ravel()))), float(np.abs(b - Y).max())))
