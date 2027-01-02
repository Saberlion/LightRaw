"""Rewrite ONNX InstanceNormalization into standard ops for devices whose NPUCL
lacks the instancenorm kernel (e.g. Kirin9030 / Mate 80).

Key: a rank-3 input [N,C,L] with huge L makes the NPUCL inflate subgraph memory
~16x (1.4GB for an 84MB tensor). Reshaping to a rank-4 BALANCED spatial shape
[N,C,h,w] (h*w=L) before normalizing brings it back to ~169MB. So for rank != 4
we reshape to balanced rank-4, normalize over [2,3], reshape back.

Numerically stable centered form: var = E[(x-mean)^2]; y=(x-mean)/sqrt(var+eps)*s+b.
ReduceMean axes is an attribute for opset<18, a second input for opset>=18.
usage: rewrite_instancenorm.py <in.onnx> <out.onnx> [check]
Experimental: IN_OP=layernorm uses native LayerNormalization over balanced H,W.
On Mate 80 ESAM3 stage5 this is the CORRECT and faster path: the default ReduceMean
decomposition overflows fp16 on the large variance reduction and yields a wrong
mask, while native LN matches CPU ORT (see MATE80_PORTING.md).
Experimental: IN_OP=affine uses E[x^2]-mean^2 and folds normalization into y=x*a+c.
IN_OP=affine_scaled scales x by 1/256 before squaring to avoid FP16 overflow.
These change accumulation order and must pass device and full-chain golden tests;
on Mate 80 stage5 they still deviate from CPU ORT and are not adopted.
Diagnostic: IN_VAR_SCALE=s>1 scales cent before squaring in the centered decomposition
to test fp16 variance-sum overflow; on Mate 80 UNet shapes it does NOT fix the error
(the device mis-executes the avgpool/balanced-reshape reduction), see MATE80_PORTING.md.
"""
import sys, math, os
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
do_check = "check" in sys.argv[3:]
use_external = "--external" in sys.argv[3:]
m = onnx.load(src, load_external_data=not use_external)
try:
    inf = shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
    shapes = {v.name: [d.dim_value if d.HasField("dim_value") else None
                       for d in v.type.tensor_type.shape.dim]
              for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
    dtypes = {v.name: v.type.tensor_type.elem_type
              for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
except Exception:
    shapes = {}
    dtypes = {}
g = m.graph
opset = max((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), default=13)

def const(name, arr):
    g.initializer.append(numpy_helper.from_array(np.asarray(arr), name))
    return name

def reducemean(inp, out, axes_list, p, work, in_dtype, is_var=False):
    # Mate 80 NPUCL rejects ReduceMean (both libs) and GlobalAveragePool (NZ). Mean over
    # H,W via two-stage MatMul-ones: reshape [N,C,h,w]->[N*C*h,w], MatMul ones[w,1] (sum
    # over w, k=w<9000), reshape [N*C,h], MatMul ones[h,1] (sum over h, k=h<9000),
    # reshape [N,C,1,1], divide by h*w. Only 2 MatMuls (no split-K node explosion).
    N, C, h, w = work
    mode = os.environ.get("IN_VAR_OP") if is_var else os.environ.get("IN_MEAN_OP")
    if mode == "matmul_split":
        # Direct rank-3 reduction without spatial reshape. Split K below the
        # Mate 80 cube's 9000 limit, sum partials, and divide by L. This avoids
        # both the broken rank-3->4 reshape and unsupported AvgPoolV2 partitions.
        nodes = []
        reduce_in = inp
        if in_dtype == 10:
            reduce_in = p + out + "_in32"
            nodes.append(helper.make_node("Cast", [inp], [reduce_in], to=1))
        length = h * w
        NC = N * C
        flat = p + out + "_flat"
        nodes.append(helper.make_node("Reshape", [reduce_in, const(p + out + "_flat_shape", np.array([NC, length], np.int64))], [flat]))
        partials = []
        for idx, start in enumerate(range(0, length, 8000)):
            end = min(length, start + 8000)
            sl, mm = f"{p}{out}_s{idx}", f"{p}{out}_mm{idx}"
            nodes.append(helper.make_node("Slice", [flat,
                const(f"{p}{out}_b{idx}", np.array([start], np.int64)),
                const(f"{p}{out}_e{idx}", np.array([end], np.int64)),
                const(f"{p}{out}_a{idx}", np.array([1], np.int64))], [sl]))
            nodes.append(helper.make_node("MatMul", [sl,
                const(f"{p}{out}_ones{idx}", np.ones((end - start, 1), np.float32))], [mm]))
            partials.append(mm)
        acc = partials[0]
        for j, part in enumerate(partials[1:]):
            nxt = f"{p}{out}_acc{j}"
            nodes.append(helper.make_node("Add", [acc, part], [nxt]))
            acc = nxt
        total = p + out + "_total"
        nodes.append(helper.make_node("Div", [acc, const(p + out + "_invL", np.array(float(length), np.float32))], [total]))
        result = p + out + "_result"
        nodes.append(helper.make_node("Reshape", [total, const(p + out + "_out_shape", np.array([N, C, 1, 1], np.int64))], [result]))
        if in_dtype == 10:
            nodes.append(helper.make_node("Cast", [result], [out], to=10))
        else:
            nodes.append(helper.make_node("Identity", [result], [out]))
        return nodes
    if mode == "avgpool1d":
        nodes = []
        pool_in, pool_out = inp, out
        if in_dtype == 10:
            pool_in, pool_out = p + out + "_pin32", p + out + "_pout32"
            nodes.append(helper.make_node("Cast", [inp], [pool_in], to=1))
        nodes += pool1d(pool_in, pool_out, w, p + out)
        if in_dtype == 10:
            nodes.append(helper.make_node("Cast", [pool_out], [out], to=10))
        return nodes
    if mode == "reducesum":
        nodes = []
        sum_in, sum_out = inp, p + out + "_sum"
        if in_dtype == 10:
            sum_in = p + out + "_sin32"
            nodes.append(helper.make_node("Cast", [inp], [sum_in], to=1))
        nodes.append(helper.make_node("ReduceSum", [sum_in, const(p + out + "_axes", np.array([2, 3], np.int64))],
                                      [sum_out], keepdims=1))
        scale = p + out + "_scale"
        g.initializer.append(numpy_helper.from_array(np.array(h * w, np.float32), scale))
        div_out = p + out + "_div32" if in_dtype == 10 else out
        nodes.append(helper.make_node("Div", [sum_out, scale], [div_out]))
        if in_dtype == 10:
            nodes.append(helper.make_node("Cast", [div_out], [out], to=10))
        return nodes
    if mode in ("avgpool2", "avgpool_safe"):
        pool_in = inp
        nodes = []
        if in_dtype == 10:
            pool_in = p + out + "_pin32"
            nodes.append(helper.make_node("Cast", [inp], [pool_in], to=1))
        mid = p + out + "_mid"
        if mode == "avgpool_safe":
            nodes += pool_axis(pool_in, mid, w, 3, p + out + "_w")
        else:
            nodes.append(helper.make_node("AveragePool", [pool_in], [mid], kernel_shape=[1, w],
                                          strides=[1, w], pads=[0, 0, 0, 0], count_include_pad=0))
        pool_out = out
        if in_dtype == 10:
            pool_out = p + out + "_pout32"
        if mode == "avgpool_safe":
            nodes += pool_axis(mid, pool_out, h, 2, p + out + "_h")
        else:
            nodes.append(helper.make_node("AveragePool", [mid], [pool_out], kernel_shape=[h, 1],
                                          strides=[h, 1], pads=[0, 0, 0, 0], count_include_pad=0))
        if in_dtype == 10:
            nodes.append(helper.make_node("Cast", [pool_out], [out], to=10))
        return nodes
    if mode == "avgpool":
        # Equivalent mean over the balanced rank-4 spatial dimensions without a
        # 4D->2D reshape/MatMul (which misorders rows on the Mate 80 NPU).
        pool_in, pool_out = inp, out
        nodes = []
        if in_dtype == 10:
            pool_in, pool_out = p + out + "_pin32", p + out + "_pout32"
            nodes.append(helper.make_node("Cast", [inp], [pool_in], to=1))
        nodes.append(helper.make_node("AveragePool", [pool_in], [pool_out], kernel_shape=[h, w],
                                      strides=[h, w], pads=[0, 0, 0, 0], count_include_pad=0))
        if in_dtype == 10:
            nodes.append(helper.make_node("Cast", [pool_out], [out], to=10))
        return nodes
    NC = N * C
    nodes = []
    reduce_in = inp
    if in_dtype == 10:
        reduce_in = p + out + "_in32"
        nodes.append(helper.make_node("Cast", [inp], [reduce_in], to=1))
    f1 = p + out + "_f1"; s1 = p + out + "_s1"; f2 = p + out + "_f2"; s2 = p + out + "_s2"
    onesw = p + out + "_onesw"; onesh = p + out + "_onesh"
    g.initializer.append(numpy_helper.from_array(np.ones((w, 1), np.float32), onesw))
    g.initializer.append(numpy_helper.from_array(np.ones((h, 1), np.float32), onesh))
    nodes.append(helper.make_node("Reshape", [reduce_in, const(p+out+"_sh1", [NC*h, w])], [f1]))
    nodes.append(helper.make_node("MatMul", [f1, onesw], [s1]))
    nodes.append(helper.make_node("Reshape", [s1, const(p+out+"_sh2", [NC, h])], [f2]))
    nodes.append(helper.make_node("MatMul", [f2, onesh], [s2]))
    resh = p + out + "_resh"
    nodes.append(helper.make_node("Reshape", [s2, const(p+out+"_shnc", [N, C, 1, 1])], [resh]))
    Lc = p + out + "_L"
    g.initializer.append(numpy_helper.from_array(np.array(h*w, np.float32), Lc))
    div_out = p + out + "_out32" if in_dtype == 10 else out
    nodes.append(helper.make_node("Div", [resh, Lc], [div_out]))
    if in_dtype == 10:
        nodes.append(helper.make_node("Cast", [div_out], [out], to=10))
    return nodes

def balanced(L):
    for d in range(int(math.isqrt(L)), 0, -1):
        if L % d == 0:
            return d, L // d
    return 1, L

def pool_axis(inp, out, axis_len, axis, p):
    """Exact mean along W or H using AveragePool kernels no wider than 256."""
    tile = axis_len
    for d in range(min(256, axis_len), 0, -1):
        if axis_len % d == 0:
            tile = d
            break
    kernel = [1, tile] if axis == 3 else [tile, 1]
    if tile == axis_len:
        return [helper.make_node("AveragePool", [inp], [out], kernel_shape=kernel,
                                 strides=kernel, pads=[0, 0, 0, 0], count_include_pad=0)]
    tiles = axis_len // tile
    mid = p + "_mid"
    kernel2 = [1, tiles] if axis == 3 else [tiles, 1]
    return [helper.make_node("AveragePool", [inp], [mid], kernel_shape=kernel,
                             strides=kernel, pads=[0, 0, 0, 0], count_include_pad=0),
            helper.make_node("AveragePool", [mid], [out], kernel_shape=kernel2,
                             strides=kernel2, pads=[0, 0, 0, 0], count_include_pad=0)]

def pool1d(inp, out, length, p):
    """Exact mean of rank-3 [N,C,L] without reshaping to rank-4."""
    nodes = []
    cur, cur_len = inp, length
    stage = 0
    while cur_len > 1:
        tile = cur_len
        for d in range(min(256, cur_len), 0, -1):
            if cur_len % d == 0:
                tile = d
                break
        nxt = out if cur_len == tile else f"{p}_s{stage}"
        nodes.append(helper.make_node("AveragePool", [cur], [nxt], kernel_shape=[tile],
                                      strides=[tile], count_include_pad=0))
        cur, cur_len = nxt, cur_len // tile
        stage += 1
    return nodes

new_nodes = []
cnt = 0
info = {}
for n in g.node:
    if n.op_type != "InstanceNormalization":
        new_nodes.append(n)
        continue
    x, s, b = n.input[0], n.input[1], n.input[2]
    eps = next((a.f for a in n.attribute if a.name == "epsilon"), 1e-5)
    y = n.output[0]
    sh = shapes.get(x) or [1, -1, -1]
    rank = len(sh)
    p = f"in{cnt}_"
    # work in balanced rank-4 to avoid NPUCL rank-3 memory inflation
    if rank == 4 and all(isinstance(d, int) for d in sh):
        xin = x; work = sh; pre = []; post = []
    elif os.environ.get("IN_MEAN_OP") == "avgpool1d" and os.environ.get("IN_VAR_OP") == "avgpool1d":
        N, C = sh[0], sh[1]
        L = 1
        for d in sh[2:]:
            L *= (d if isinstance(d, int) and d > 0 else 1)
        work = [N, C, 1, L]
        xin = x; pre = []; post = []
    else:
        N, C = sh[0], sh[1]
        L = 1
        for d in sh[2:]:
            L *= (d if isinstance(d, int) and d > 0 else 1)
        if L <= 0 or any(isinstance(d, int) and d < 0 for d in sh):
            print(f"warning: {n.name} input {x} has non-positive shape {sh}; normalized spatial size {L}")
        h, w = balanced(max(1, L))
        work = [N if isinstance(N, int) else 1, C if isinstance(C, int) else -1, h, w]
        xw = p + "x4"
        pre = [helper.make_node("Reshape", [x, const(p+"sh4", np.array(work, np.int64))], [xw])]
        xin = xw
        post = [helper.make_node("Reshape", [p+"y4", const(p+"shback", np.array(sh, np.int64))], [y])]
    axes_list = [2, 3]
    in_dtype = dtypes.get(x)
    np_dtype = np.float16 if in_dtype == 10 else np.float32
    eps_c = const(p+"eps", np.array(eps, np_dtype))
    rank3_direct = os.environ.get("IN_MEAN_OP") == "avgpool1d" and os.environ.get("IN_VAR_OP") == "avgpool1d"
    shp_values = [1, -1, 1] if rank3_direct else [1, -1, 1, 1]
    shp = const(p+"shp", np.array(shp_values, np.int64))
    mean=p+"mean"; cent=p+"cent"; sq=p+"sq"; var=p+"var"; ve=p+"ve"; std=p+"std"
    norm=p+"norm"; sb=p+"sb"; bb=p+"bb"; sc=p+"sc"; y4=p+"y4"
    if os.environ.get("IN_OP") in ("affine", "affine_scaled"):
        # Experimental E[x^2]-mean(x)^2 variance plus output-affine folding:
        # y = x * (s/std) + (b - mean*s/std). Only x^2 and the final Mul/Add
        # touch the large feature map; all variance/scale arithmetic is per-channel.
        nn = []
        nn += reducemean(xin, mean, axes_list, p, work, in_dtype)
        scaled = os.environ.get("IN_OP") == "affine_scaled"
        scale_c = const(p+"xscale", np.array(1.0 / 256.0, np_dtype)) if scaled else None
        square_in = p + "square_in"
        if scaled:
            nn.append(helper.make_node("Mul", [xin, scale_c], [square_in]))
            nn.append(helper.make_node("Mul", [square_in, square_in], [sq]))
        else:
            nn.append(helper.make_node("Mul", [xin, xin], [sq]))
        ex2 = p + "ex2"
        nn += reducemean(sq, ex2, axes_list, p, work, in_dtype, is_var=True)
        mean2, shift = p + "mean2", p + "shift"
        out_name = y4 if post else y
        mean_for_var = mean
        if scaled:
            mean_for_var = p + "mean_scaled"
            nn.append(helper.make_node("Mul", [mean, scale_c], [mean_for_var]))
        nn += [
            helper.make_node("Mul", [mean_for_var, mean_for_var], [mean2]),
            helper.make_node("Sub", [ex2, mean2], [p + "var_scaled" if scaled else var]),
            helper.make_node("Add", [var, eps_c], [ve]),
            helper.make_node("Sqrt", [ve], [std]),
            helper.make_node("Reshape", [s, shp], [sb]),
            helper.make_node("Reshape", [b, shp], [bb]),
            helper.make_node("Div", [sb, std], [norm]),
            helper.make_node("Mul", [mean, norm], [cent]),
            helper.make_node("Sub", [bb, cent], [shift]),
            helper.make_node("Mul", [xin, norm], [sc]),
            helper.make_node("Add", [sc, shift], [out_name]),
        ]
        if scaled:
            # Insert before the epsilon addition: restore the original variance scale.
            var_node = next(node for node in nn if node.op_type == "Add" and node.output[0] == ve)
            restore = helper.make_node("Mul", [p + "var_scaled", const(p+"var_restore", np.array(65536.0, np_dtype))], [var])
            nn.insert(nn.index(var_node), restore)
        new_nodes.extend(pre + nn + post)
        mode = "affine_scaled" if scaled else "affine"
        info[f"rank{rank}_{mode}"] = info.get(f"rank{rank}_{mode}", 0) + 1
        cnt += 1
        continue
    if os.environ.get("IN_OP") == "layernorm":
        # Experimental native-LN path: normalize the balanced H,W view directly,
        # then apply the original per-channel affine parameters. This avoids the
        # explicit mean/variance reductions and the large broadcast Sub/Mul/Div.
        ones = const(p+"ln_ones", np.ones(work[2:], np_dtype))
        zeros = const(p+"ln_zeros", np.zeros(work[2:], np_dtype))
        out_name = y4 if post else y
        nn = [
            helper.make_node("LayerNormalization", [xin, ones, zeros], [norm], axis=2, epsilon=eps),
            helper.make_node("Reshape", [s, shp], [sb]),
            helper.make_node("Reshape", [b, shp], [bb]),
            helper.make_node("Mul", [norm, sb], [sc]),
            helper.make_node("Add", [sc, bb], [out_name]),
        ]
        new_nodes.extend(pre + nn + post)
        info[f"rank{rank}_layernorm"] = info.get(f"rank{rank}_layernorm", 0) + 1
        cnt += 1
        continue
    nn = []
    # Only the reductions accumulate in fp32; the large feature-map arithmetic
    # stays fp16 so the segment still fits the Mate 80 NPU memory budget.
    nn += reducemean(xin, mean, axes_list, p, work, in_dtype)
    nn += [helper.make_node("Sub", [xin, mean], [cent])]
    # IN_VAR_SCALE=s>1 scales cent by 1/s before squaring so the fp16 variance sum
    # cannot overflow on large feature maps, then restores var*s^2. The final
    # normalize still uses the unscaled cent, preserving accuracy. Stays on NPU
    # (avgpool/MatMul reductions), unlike native LayerNorm which fe_lib rejects.
    var_scale = float(os.environ.get("IN_VAR_SCALE", "0") or 0)
    if var_scale > 1:
        cs = p + "cent_s"
        nn.append(helper.make_node("Mul", [cent, const(p + "inv_s", np.array(1.0 / var_scale, np_dtype))], [cs]))
        nn.append(helper.make_node("Mul", [cs, cs], [sq]))
        vs = p + "var_s"
        nn += reducemean(sq, vs, axes_list, p, work, in_dtype, is_var=True)
        nn.append(helper.make_node("Mul", [vs, const(p + "s2", np.array(var_scale * var_scale, np_dtype))], [var]))
    else:
        nn.append(helper.make_node("Mul", [cent, cent], [sq]))
        nn += reducemean(sq, var, axes_list, p, work, in_dtype, is_var=True)
    nn += [
        helper.make_node("Add", [var, eps_c], [ve]),
        helper.make_node("Sqrt", [ve], [std]),
        helper.make_node("Div", [cent, std], [norm]),
    ]
    out_name = y4 if post else y
    nn += [
        helper.make_node("Reshape", [s, shp], [sb]),
        helper.make_node("Reshape", [b, shp], [bb]),
        helper.make_node("Mul", [norm, sb], [sc]),
        helper.make_node("Add", [sc, bb], [out_name]),
    ]
    new_nodes.extend(pre + nn + post)
    info[f"rank{rank}"] = info.get(f"rank{rank}", 0) + 1
    cnt += 1
del g.node[:]
g.node.extend(new_nodes)
del g.value_info[:]
# --external preserves the source's external weight references; only the small
# rewrite constants are inline, avoiding the 2 GiB protobuf serialization limit.
onnx.save(m, dst)
print(f"rewrote {cnt} InstanceNormalization; {info}; nodes now {len(g.node)}")

if do_check:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    rng = np.random.default_rng(3)
    a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    feeds = {}
    for i in a.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in i.shape]
        feeds[i.name] = rng.standard_normal(shape).astype(np.float32)
    ya = a.run(None, feeds); yb = b.run(None, feeds)
    for k, (u, v) in enumerate(zip(ya, yb)):
        u = u.astype(np.float64).ravel(); v = v.astype(np.float64).ravel()
        cos = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30))
        print(f"out{k}: cos {cos:.8f} maxdiff {np.abs(u-v).max():.6f} meanabs {np.abs(u-v).mean():.6f}")
