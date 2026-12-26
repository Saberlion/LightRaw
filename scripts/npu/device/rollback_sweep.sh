#!/system/bin/sh
# Rollback sweep: load every model in a directory with zero inputs and report
# for each whether the device compiler kept it on the NPU.
# usage: sh rollback_sweep.sh <dir-with-models> [pattern]
D=${1:-.}
PAT=${2:-*.om}
cd $D || exit 1
export LD_LIBRARY_PATH=$D
echo "model | init/run | rollback | flagged node types"
for m in $PAT; do
  sizes=$(./om_contract "$m" 2>/dev/null | grep 'IN\[' | sed -E 's/.*bytes=//')
  n=$(echo "$sizes" | grep -c .)
  args=""
  k=0
  for s in $sizes; do dd if=/dev/zero of=in_$k.bin bs=$s count=1 2>/dev/null; args="$args in_$k.bin"; k=$((k+1)); done
  hilog -r >/dev/null 2>&1
  ./om_run_opt "$m" sweep_out $args > sweep.log 2>&1
  run=$(grep -E 'Run =' sweep.log | sed -E 's/Run = ([0-9]+), ([0-9.]+) ms.*/\1 \2ms/')
  [ -z "$run" ] && run="(no Run line) $(grep -E 'failed|Signal|init' sweep.log | tr '\n' ' ')"
  if hilog -x 2>/dev/null | grep -E 'om_run_opt' | grep -qiE 'rollback to CPU'; then rb="CPU"; else rb="npu"; fi
  flagged=$(hilog -x 2>/dev/null | grep -E 'om_run_opt' | grep -E 'succ\[0\]' | sed -E 's/.*type=([A-Za-z0-9]*)\].*/\1/' | sort | uniq -c | sort -rn | head -n 4 | tr '\n' ';' | tr -s ' ')
  echo "$m | $run | $rb | $flagged"
done
rm -f in_*.bin sweep_out.*.bin sweep.log
