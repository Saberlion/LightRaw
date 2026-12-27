#!/bin/bash
# Compile every chain piece: kernels with ATC (custom op), phases with OMG
# (standard ops). usage: build_chain.sh <chain_dir>
# Run inside WSL after build_deform_kernels.sh installed the vendor package.
CHAIN=${1:-/home/w/cann92/work/birefnet/chain}
S=$(cd "$(dirname "$(realpath "$0")")" && pwd)
PY=${KIRIN_PYTHON_VENV:-/home/w/cann92/venv310}/bin/python
cd "$CHAIN" || exit 1
echo "== kernels"
for k in kernel_*.onnx; do
  shape=$($PY - "$k" <<'EOF'
import onnx, sys
m = onnx.load(sys.argv[1], load_external_data=False)
print(";".join(f"{i.name}:{','.join(str(d.dim_value) for d in i.type.tensor_type.shape.dim)}" for i in m.graph.input))
EOF
)
  bash "$S/compile_kernel_atc.sh" "$CHAIN/$k" "$CHAIN/${k%.onnx}" "$shape"
done
echo "== phases"
for p in phase_0 phase_1 phase_2 phase_3 phase_4 phase_5; do
  [ -f "$p.onnx" ] || continue
  bash "$S/../esam3_decoder/4_omg_compile.sh" "$CHAIN/$p.onnx" "$p" omc 2>&1 | grep -E 'omg rc=|not supported|unique unsupported|partition' | sed "s/^/$p: /"
done
