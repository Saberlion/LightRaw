#!/bin/sh
# Run one .om model and report device-side CPUCL fallback / unsupported operators.
# Deploy om_run_perf + model + inputs into one device directory first, then run:
#   sh check_rollback.sh <model.om> [input0.bin input1.bin ...]
# Inputs are read from the current directory; with no input arguments the runner
# usage text is printed. Use run_standalone.ps1 to create zero-input files first.
MODEL=$1
if [ -z "$MODEL" ]; then
  echo "usage: sh check_rollback.sh <model.om> [input0.bin ...]" >&2
  exit 64
fi
shift
export LD_LIBRARY_PATH=/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64:$PWD
hilog -G 64M >/dev/null 2>&1
hilog -r >/dev/null 2>&1
./om_run_perf "$MODEL" rollback_out "$@" 2>&1 | grep -E 'Run =|failed|init'
echo '=== partition/unsupported diagnostics:'
hilog -x 2>/dev/null | grep -iE 'Partition of type|rollback|CPUCL|check support succ|not supported in|cpu_runtime' | tail -30
