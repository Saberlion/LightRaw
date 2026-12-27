#!/bin/sh
# Device side of kernel_iso_test.sh: run every chain kernel once with its exact
# stub-model inputs (already staged under /data/local/tmp/birefnet/iso/<name>/).
# usage (on the device): sh kernel_iso_run.sh [model_prefix=kernel_]
cd /data/local/tmp/birefnet/iso || exit 1
R=/data/local/tmp/birefnet/chain
pfx=${1:-kernel_}
for name in 34x1 34x9 38x49 66x1 66x9 70x49 130x1 130x9 134x49 258x1 258x9 262x49; do
  [ -d "$name" ] || mkdir -p "$name"
  ( cd "$name" && rm -f out.0.bin && $R/om_run_perf $R/${pfx}$name.omc out feat.f16 loc.f32 mod.f16 2>&1 | grep -E 'Run =|fail' | sed "s/^/$name: /" )
done
