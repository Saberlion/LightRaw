"""Generate the plan-driven hybrid-runner dataflow for segmented OSOR UNet .om files.
Inputs/outputs keep the segmenter's sorted ONNX names. The runner receives the image
through root blob "input" and may zero-fill other root inputs with ZERO_ROOT_INPUTS=1.
usage: make_unet_plan.py <seg_dir> <plan.txt> [model_prefix]
"""
import os
import sys
import onnx

seg_dir, out_path = sys.argv[1], sys.argv[2]
model_prefix = sys.argv[3] if len(sys.argv) > 3 else "unet_seg"
lines = []
k = 0
while True:
    path = os.path.join(seg_dir, f"unet_seg{k}.onnx")
    if not os.path.exists(path):
        break
    m = onnx.load(path, load_external_data=False)
    ins = ",".join(i.name for i in m.graph.input)
    outs = ",".join(o.name for o in m.graph.output)
    lines.append(f"{model_prefix}{k}.om {ins} {outs}")
    k += 1
if k == 0:
    raise SystemExit(f"no unet_seg*.onnx under {seg_dir}")
# The hybrid runner writes the blob named "final" as the chain output.
parts = lines[-1].split()
if len(parts) == 3 and "," not in parts[2]:
    parts[2] = "final"
    lines[-1] = " ".join(parts)
with open(out_path, "w", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote {out_path} with {k} segments")
