#!/bin/bash
# Isolated golden test of all 12 chain kernels: exact inputs and references come from the
# host stub model (export it with BIREFNET_DUMP_STUB=1), each kernel runs alone on the
# device, and outputs are compared element-wise. Use this after every kernel change: the
# chain-level comparison cannot tell a kernel bug from contaminated upstream inputs.
#   host:   kernel_iso_test.sh dump      -> writes $OUT/<name>/{feat.f16,loc.f32,mod.f16,ref.f16}
#   device: sh kernel_iso_run.sh         (after pushing <name>/feat.f16 loc.f32 mod.f16)
#   host:   kernel_iso_test.sh cmp       (after pulling <name>/out.0.bin to $OUT/<name>/got.f16)
set -u
S=$(cd "$(dirname "$(realpath "$0")")" && pwd)
PY=${KIRIN_PYTHON_VENV:-/home/w/cann92/venv310}/bin/python
STUB=${BIREFNET_STUB:-/home/w/cann92/work/birefnet/birefnet_ds_stubrun.onnx.stub.onnx}
X=${BIREFNET_INPUT:-/mnt/c/workspace/LightRaw/tmp-npu/birefnet/natural1024.f32}
OUT=${BIREFNET_ISO_DIR:-/mnt/c/workspace/LightRaw/tmp-npu/birefnet/x90/iso}
# kernel shape | block prefix (ends with /atrous_conv/); decoder_block4/3/2/1 are H=32/64/128/256
TABLE="34x1|/squeeze_module/squeeze_module.0/dec_att/aspp1/atrous_conv/
34x9|/squeeze_module/squeeze_module.0/dec_att/aspp_deforms.1/atrous_conv/
38x49|/squeeze_module/squeeze_module.0/dec_att/aspp_deforms.2/atrous_conv/
66x1|/decoder/decoder_block3/dec_att/aspp1/atrous_conv/
66x9|/decoder/decoder_block3/dec_att/aspp_deforms.1/atrous_conv/
70x49|/decoder/decoder_block3/dec_att/aspp_deforms.2/atrous_conv/
130x1|/decoder/decoder_block2/dec_att/aspp1/atrous_conv/
130x9|/decoder/decoder_block2/dec_att/aspp_deforms.1/atrous_conv/
134x49|/decoder/decoder_block2/dec_att/aspp_deforms.2/atrous_conv/
258x1|/decoder/decoder_block1/dec_att/aspp1/atrous_conv/
258x9|/decoder/decoder_block1/dec_att/aspp_deforms.1/atrous_conv/
262x49|/decoder/decoder_block1/dec_att/aspp_deforms.2/atrous_conv/"
case "${1:-}" in
  dump)
    echo "$TABLE" | while IFS='|' read -r name prefix; do
      [ -z "$name" ] && continue
      mkdir -p "$OUT/$name"
      "$PY" "$S/dump_block_io.py" "$STUB" "$X" "$prefix" "$OUT/$name" > /dev/null || echo "dump failed $name"
    done
    echo "dumped to $OUT"
    ;;
  cmp)
    echo "$TABLE" | while IFS='|' read -r name prefix; do
      [ -z "$name" ] && continue
      printf "%-8s " "$name"
      "$PY" "$S/compare_raw.py" "$OUT/$name/got.f16" "$OUT/$name/ref.f16" f16
    done
    ;;
  *)
    echo "usage: $0 dump|cmp"; exit 64
    ;;
esac
