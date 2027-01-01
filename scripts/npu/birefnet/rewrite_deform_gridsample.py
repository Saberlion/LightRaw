"""Decompose the BiRefNet DeformableSample custom op into standard GridSample ops so the
sampling kernels run on CPU ORT (Mate 80 has no arch-3113 custom-op build). Semantics from
deformable_sample.cpp: loc is absolute pixel coords (y,x) in the padded feature, clamped to
border, bilinear, times mod, output concatenated over k (C*K channels).
Equivalent: grid=((2*coord+1)/size-1), GridSample(bilinear, border, align_corners=False).
usage: rewrite_deform_gridsample.py <kernel.onnx> <out.onnx> [check]
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

src, dst = sys.argv[1], sys.argv[2]
do_check = len(sys.argv) > 3
m = onnx.load(src)
g = m.graph
sh = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in g.input}
node = next(n for n in g.node if n.op_type == "DeformableSample")
feat, loc, mod = node.input[0], node.input[1], node.input[2]
out = node.output[0]
C, Hp, Wp = sh[feat][1], sh[feat][2], sh[feat][3]
K = sh[loc][1] // 2
H, W = sh[loc][2], sh[loc][3]

def const(name, arr, dt=np.float32):
    t = numpy_helper.from_array(np.asarray(arr, dt), name); g.initializer.append(t); return name

nn = [helper.make_node("Cast", [feat], ["featf"], to=TensorProto.FLOAT)]
parts = []
for k in range(K):
    p = f"k{k}_"
    ly = p+"ly"; lx = p+"lx"; gx = p+"gx"; gy = p+"gy"; grid = p+"grid"; gridt = p+"gridt"
    samp = p+"samp"; mk = p+"mk"; wt = p+"wt"
    nn += [
        helper.make_node("Slice", [loc, const(p+"s0",[2*k],np.int64), const(p+"e0",[2*k+1],np.int64), const(p+"ax",[1],np.int64)], [ly]),
        helper.make_node("Slice", [loc, const(p+"s1",[2*k+1],np.int64), const(p+"e1",[2*k+2],np.int64), const(p+"ax1",[1],np.int64)], [lx]),
        helper.make_node("Mul", [lx, const(p+"two",2.0)], [p+"lx2"]),
        helper.make_node("Add", [p+"lx2", const(p+"one",1.0)], [p+"lx2p1"]),
        helper.make_node("Div", [p+"lx2p1", const(p+"wp",float(Wp))], [p+"lxn"]),
        helper.make_node("Sub", [p+"lxn", const(p+"one2",1.0)], [gx]),
        helper.make_node("Mul", [ly, const(p+"two2",2.0)], [p+"ly2"]),
        helper.make_node("Add", [p+"ly2", const(p+"one3",1.0)], [p+"ly2p1"]),
        helper.make_node("Div", [p+"ly2p1", const(p+"hp",float(Hp))], [p+"lyn"]),
        helper.make_node("Sub", [p+"lyn", const(p+"one4",1.0)], [gy]),
        helper.make_node("Concat", [gx, gy], [grid], axis=1),
        helper.make_node("Transpose", [grid], [gridt], perm=[0,2,3,1]),
        helper.make_node("GridSample", ["featf", gridt], [samp], mode="bilinear", padding_mode="border", align_corners=0),
        helper.make_node("Slice", [mod, const(p+"ms",[k],np.int64), const(p+"me",[k+1],np.int64), const(p+"max",[1],np.int64)], [mk]),
        helper.make_node("Cast", [mk], [p+"mkf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", [samp, p+"mkf"], [wt]),
    ]
    parts.append(wt)
# output channel = c*K+k (c-major, per deformable_sample.cpp): stack k, transpose, flatten
ups = []
for i, wt in enumerate(parts):
    u = f"up{i}"
    nn.append(helper.make_node("Unsqueeze", [wt, const(f"uax{i}", [1], np.int64)], [u]))
    ups.append(u)
nn.append(helper.make_node("Concat", ups, ["stackf"], axis=1))                 # [1,K,C,H,W]
nn.append(helper.make_node("Transpose", ["stackf"], ["stackt"], perm=[0, 2, 1, 3, 4]))  # [1,C,K,H,W]
nn.append(helper.make_node("Reshape", ["stackt", const("oshp", [1, C*K, H, W], np.int64)], ["outf"]))
nn.append(helper.make_node("Cast", ["outf"], [out], to=TensorProto.FLOAT16))
g.node.remove(node)
g.node.extend(nn)
# bump opset for GridSample
for o in m.opset_import:
    if o.domain in ("", "ai.onnx") and o.version < 16:
        o.version = 16
del g.value_info[:]
onnx.save(m, dst)
print(f"decomposed DeformableSample C={C} K={K} Hp={Hp} Wp={Wp} H={H} W={W} -> {len(nn)} nodes")

if do_check:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    rng = np.random.default_rng(5)
    featv = rng.standard_normal((1,C,Hp,Wp)).astype(np.float32)
    locv = rng.uniform(-2, max(Hp,Wp)+2, (1,2*K,H,W)).astype(np.float32)
    modv = rng.standard_normal((1,K,H,W)).astype(np.float32)
    # numpy reference (matches deformable_sample.cpp)
    ref = np.zeros((1,C*K,H,W), np.float32)
    for k in range(K):
        y = np.clip(locv[0,2*k], 0, Hp-1); x = np.clip(locv[0,2*k+1], 0, Wp-1)
        x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
        x1 = np.minimum(x0+1, Wp-1); y1 = np.minimum(y0+1, Hp-1)
        wx = x-x0; wy = y-y0
        for c in range(C):
            f = featv[0,c]
            v = (1-wx)*(1-wy)*f[y0,x0] + wx*(1-wy)*f[y0,x1] + (1-wx)*wy*f[y1,x0] + wx*wy*f[y1,x1]
            ref[0,c*K+k] = v*modv[0,k]
    sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    got = sess.run(None, {feat:featv.astype(np.float16), loc:locv, mod:modv.astype(np.float16)})[0]
    d = np.abs(got.astype(np.float64)-ref.astype(np.float64))
    gf=got.astype(np.float64).ravel(); rf=ref.astype(np.float64).ravel()
    cos = float(gf@rf/(np.linalg.norm(gf)*np.linalg.norm(rf)+1e-30))
    print(f"check: cos {cos:.8f} maxdiff {d.max():.6f} meanabs {d.mean():.6f}")
