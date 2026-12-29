"""X90: the width-direction Concat that `8_x90_pad_reflect_to_concat.py`
builds for every reflect Pad can be written as one MatMul with a 0/1 selection
matrix on the last axis:

    x [N,C,H,W] -> Reshape [N*C*H, W] -> MatMul(E [W, W+2p]) -> Reshape

The host result is bit-identical to step 8.  On X90 this step is only a win
together with the `matmul` form of step 10 (build_x90.sh):

* Alone (step-8 graph otherwise unchanged) it is a loss: the 76 width Concats
  only cost about 75 ms together (`executor_concat_w_5d` on whole-row
  fragments) and the MatMul form needs layout conversions around every site
  (1715 ms against 1620 ms).  With the largest site included the model fails
  to run (`Run = 0x560C0808`), so that site is skipped.
* With the step-10 MatMul upsample the device compiler runs the FFC blocks in
  its plain layout, where those Concats take 6-19 ms each; the MatMul form
  then keeps every site near 2 ms (whole model 1465 -> 901 ms).
* It also removes most of the model's numerical error: on the natural
  acceptance input the mask-region PSNR against the fp32 reference goes from
  43.70 dB (the previously accepted value) to 56.89 dB, mean deviation 0.588 ->
  0.167, pixels off by more than 10: 231 -> 1.  Rewriting the first half of
  the FFC pad sites alone gives the same result; the pad constructions are
  exact in isolated micro models (with and without the following conv), so
  the mechanism inside the compiled whole graph is not located.

usage: 9_x90_pad_w_to_matmul.py <in.onnx (output of step 8)> <out.onnx> [skip,site,numbers]"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
skip = {int(s) for s in sys.argv[3].split(",")} if len(sys.argv) > 3 else set()
m = onnx.load(src)
m = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False)
g = m.graph
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input)}
inits = {i.name: i for i in g.initializer}
producers = {o: n for n in g.node for o in n.output}
consumers = {}
for n in g.node:
    for i in n.input:
        consumers.setdefault(i, []).append(n)


def int_init(name):
    return [int(v) for v in numpy_helper.to_array(inits[name]).reshape(-1)]


done = 0
for n in list(g.node):
    if n.op_type != "Concat" or n.name.split("_")[0] != "x90pad" or not n.name.endswith("_out"):
        continue
    tag = n.name[: -len("_out")]
    if int(tag.split("_")[1]) in skip:
        continue
    w_slices = [i for i in n.input if producers[i].op_type == "Slice"]
    xh = [i for i in n.input if i not in w_slices]
    assert len(xh) == 1
    xh = xh[0]
    rows = producers[xh]
    assert rows.op_type == "Concat" and helper.get_attribute_value(next(a for a in rows.attribute if a.name == "axis")) == 2
    row_slices = [i for i in rows.input if producers[i].op_type == "Slice"]
    x = producers[row_slices[0]].input[0]
    shape = shapes[x]
    assert shape and len(shape) == 4 and shape[3] > 0, (n.name, shape)
    N, C, H, W = [int(d) for d in shape]
    p = len([s for s in w_slices if producers[s].name.rsplit("_", 1)[-1].startswith("l")])
    assert 2 * p == len(w_slices), (n.name, w_slices)
    W_out = W + 2 * p
    cols = [p - j for j in range(p)] + [j - p for j in range(p, p + W)] + [W - 2 - (j - W - p) for j in range(W + p, W_out)]
    E = np.zeros((W, W_out), np.float32)
    for j, i in enumerate(cols):
        E[i, j] = 1.0
    for k in range(p):
        lsl = producers[f"{tag}_l{k}"]
        rsl = producers[f"{tag}_r{k}"]
        assert int_init(lsl.input[1]) == [p - k] and int_init(lsl.input[2]) == [p - k + 1]
        assert int_init(rsl.input[1]) == [-(k + 2)] and int_init(rsl.input[2]) == [-(k + 1)]
    g.initializer.append(numpy_helper.from_array(E, tag + "_wmm_e"))
    g.initializer.append(numpy_helper.from_array(np.array([N * C * H, W], np.int64), tag + "_wmm_s0"))
    g.initializer.append(numpy_helper.from_array(np.array([N, C, H, W_out], np.int64), tag + "_wmm_s1"))
    index = list(g.node).index(rows)
    g.node.remove(n)
    new = [
        helper.make_node("Reshape", [x, tag + "_wmm_s0"], [tag + "_wmm_r0"], name=tag + "_wmm_r0"),
        helper.make_node("MatMul", [tag + "_wmm_r0", tag + "_wmm_e"], [tag + "_wmm_mm"], name=tag + "_wmm_mm"),
        helper.make_node("Reshape", [tag + "_wmm_mm", tag + "_wmm_s1"], [tag + "_wmm_x"], name=tag + "_wmm_x"),
    ]
    for k, node in enumerate(new):
        g.node.insert(index + k, node)
    # the row slices now come from the column-padded tensor; the row Concat is the result
    for s in row_slices:
        producers[s].input[0] = tag + "_wmm_x"
    for k, i in enumerate(rows.input):
        if i == x:
            rows.input[k] = tag + "_wmm_x"
    rows.output[0] = n.output[0]
    rows.name = tag + "_rows"
    for s in w_slices:
        if len(consumers.get(s, [])) == 1:
            g.node.remove(producers[s])
    done += 1
# the declared intermediate shapes are stale after the rewrite: drop them
del m.graph.value_info[:]
# The device compiler does not reorder nodes: every node must follow its
# producers (the row slices of a pad now consume the MatMul output, so the
# insertion position above is not necessarily valid).
known = {t.name for t in g.initializer} | {i.name for i in g.input}
pending, ordered = list(g.node), []
while pending:
    ready = [nn for nn in pending if all(i in known for i in nn.input if i)]
    assert ready, "cycle in the graph"
    ordered += ready
    known.update(o for nn in ready for o in nn.output)
    ready_ids = {id(nn) for nn in ready}
    pending = [nn for nn in pending if id(nn) not in ready_ids]
del g.node[:]
g.node.extend(ordered)
onnx.save(m, dst)
print(f"replaced {done} width concats with a selection MatMul before the row Concat; nodes now {len(g.node)}")
