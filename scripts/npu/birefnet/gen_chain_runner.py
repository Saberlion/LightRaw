"""Generate an on-device shell script that runs the BiRefNet chain in order.

usage: python gen_chain_runner.py <chain_dir> <graph_input_file> <final_out_file>
Each boundary tensor gets an integer id; step i writes `<prefix>.<k>.bin` for
its k-th output and the script renames them to `t<id>.bin` so later steps can
feed them back by position. Every step is checked for Run = 0 and the total
wall time is printed at the end.
"""
import json
import os
import sys

chain_dir, input_file, final_out = sys.argv[1], sys.argv[2], sys.argv[3]
with open(os.path.join(chain_dir, "chain.json")) as f:
    chain = json.load(f)

ids = {}
graph_in = chain["graph_input"]
assert len(graph_in) == 1, graph_in
ids[graph_in[0]] = "in"
lines = [
    "#!/bin/sh",
    "cd /data/local/tmp/birefnet/chain || exit 1",
    "rm -f o_*.bin t*.bin",
    "ms() { t=$(cut -d' ' -f1 /proc/uptime); echo $(( ${t%.*} * 1000 + ${t#*.} * 10 )); }",
    "start=$(ms)",
]
for step in chain["steps"]:
    if step["kind"] == "phase":
        ins = [ids[t] for t in step["inputs"]]
        outs = step["outputs"]
    else:
        ins = [ids[step["inputs"][k]] for k in ("feat", "loc", "mod")]
        outs = [step["outputs"]["out"]]
    label = step["step"]
    prefix = "o_" + label
    files = " ".join(("t%s.bin" % i) if i != "in" else "input.bin" for i in ins)
    model = step["model"].replace(".onnx", ".omc")  # chain.json names the ONNX; the device runs the .omc
    lines.append(f"r=$(./om_run_perf {model} {prefix} {files} 2>&1 | grep -E 'Run =|init=|fail|Fail')")
    lines.append(f'echo "{label}: $r"')
    lines.append(f'case "$r" in *"Run = 0"*) ;; *) echo "STEP FAILED: {label}"; exit 1;; esac')
    for k, t in enumerate(outs):
        if t in chain["graph_output"]:
            ids[t] = "final"
            lines.append(f"mv {prefix}.{k}.bin {final_out}")
        else:
            ids[t] = str(len(ids))
            lines.append(f"mv {prefix}.{k}.bin t{ids[t]}.bin")
lines.append("end=$(ms)")
lines.append('echo "chain wall ms: $((end - start))"')
lines.append(f"ls -la {final_out}")
path = os.path.join(chain_dir, "run_chain.sh")
with open(path, "w") as f:
    f.write("\n".join(lines) + "\n")
print(path, "steps", len(chain["steps"]), "boundary tensors", len(ids) - 2)
