import onnx, onnxsim
from onnx import shape_inference
W="/home/w/cann92/work/osor/"
m=onnx.load(W+"unet_rw3.onnx")
print("loaded nodes", len(m.graph.node))
sim, ok = onnxsim.simplify(m)
print("sim ok", ok, "nodes", len(sim.graph.node))
onnx.save_model(sim, W+"unet_rw3_sim.onnx", save_as_external_data=True,
                all_tensors_to_one_file=True, location="unet_rw3_sim.onnx.data", size_threshold=1024)
inf=shape_inference.infer_shapes(sim, check_type=False, strict_mode=False)
sh={v.name:[d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim] for v in list(inf.graph.value_info)+list(inf.graph.input)}
for i in sim.graph.initializer: sh.setdefault(i.name, list(i.dims))
m1=0
for n in sim.graph.node:
    if n.op_type=="MatMul":
        sa=sh.get(n.input[0]); sb=sh.get(n.input[1])
        if sa and sb and len(sa)==2 and len(sb)==2 and sa[0]==1: m1+=1
print("remaining M=1 MatMul:", m1)
