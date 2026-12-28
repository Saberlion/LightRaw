"""Print the ordered kernel sequence of a runtime profile with durations.
usage: hiai_prof_seq.py <file.prof> <run_ms> [around_ms] [context]
With around_ms, print only kernels slower than that many ms plus `context`
neighbours on each side."""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiai_prof_summary as hps  # noqa: E402

data = open(sys.argv[1], "rb").read()
run_ms = float(sys.argv[2])
around = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
context = int(sys.argv[4]) if len(sys.argv) > 4 else 3
launches, events = hps.parse(data)
starts = sorted(e for e in events if not (e[1] & 1))
ends = sorted(e for e in events if e[1] & 1)
n = min(len(launches), len(starts), len(ends))
span = max(e[2] for e in events) - min(e[2] for e in events)
us = run_ms * 1e3 / span if span else 0.0
ticks = [max(0, ends[k][2] - starts[k][2]) * us / 1e3 for k in range(n)]
if not around:
    for k in range(n):
        print(f"{k:4d} {ticks[k]:8.2f} ms  {launches[k][1][:60]}")
else:
    shown = set()
    for k in range(n):
        if ticks[k] >= around:
            for j in range(max(0, k - context), min(n, k + context + 1)):
                if j not in shown:
                    shown.add(j)
                    print(f"{j:4d} {ticks[j]:8.2f} ms  {launches[j][1][:60]}")
            print("   ...")
