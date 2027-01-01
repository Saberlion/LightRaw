#!/bin/bash
SRC=/mnt/c/workspace/LightRaw/scripts/npu/birefnet/deform_sample_op
D=/home/w/cann92/work/deform_k9030
rm -rf "$D"; mkdir -p "$D"
cp -a "$SRC/op_host" "$SRC/op_kernel" "$SRC/framework" "$SRC/CMakeLists.txt" "$D/"
sed 's/kirinx90/kirin9030/g' "$SRC/CMakePresets.json" > "$D/CMakePresets.json"
cp "$SRC/build.sh" "$D/"
echo "=== building deform_sample_op for kirin9030:"
bash "$D/build.sh" "$D" 2>&1 | tail -25