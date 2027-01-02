#!/system/bin/sh
# CPU ORT benchmark with peak VmHWM and system MemAvailable sampling.
# usage: sh ort_mem_bench.sh <threads> <model.onnx> <input.bin> [bench_dir] [shape]
# bench_dir must contain ort_bench and libonnxruntime.so; defaults to /data/local/tmp/bench.
T=${1:-4}
M=$2
I=$3
B=${4:-/data/local/tmp/bench}
SHAPE=${5:-1,3,1024,1024}
if [ -z "$M" ] || [ -z "$I" ]; then
  echo "usage: sh ort_mem_bench.sh <threads> <model.onnx> <input.bin> [bench_dir] [shape]" >&2
  exit 64
fi
export LD_LIBRARY_PATH=$B:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64
cd "$B" || exit 1
"$B/ort_bench" "$M" "$B/out.$T" "$T" 1 1 "$I" f32 "$SHAPE" > "$B/run.$T.log" 2>&1 &
pid=$!
peak=0
minavail=999999999
while kill -0 $pid 2>/dev/null; do
  hwm=$(awk '/VmHWM/{print $2}' "/proc/$pid/status" 2>/dev/null)
  av=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  [ -n "$hwm" ] && [ "$hwm" -gt "$peak" ] && peak=$hwm
  [ -n "$av" ] && [ "$av" -lt "$minavail" ] && minavail=$av
  sleep 0.5
done
wait $pid
rc=$?
echo "exit=$rc peak_hwm_kB=$peak min_avail_kB=$minavail"
tail -n 3 "$B/run.$T.log"
exit $rc
