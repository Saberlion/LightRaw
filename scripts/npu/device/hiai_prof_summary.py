"""Summarise an HIAI server-side profiling file (magic ``FORP``) per kernel type.

The runtime writes the file when a model is loaded with its "operation and maintenance"
options set to profiling (``om_run_perf`` does this when ``OM_PROFILE_DIR`` is set); the
data itself lands in ``/data/vendor/hiai/profiling/<name>.prof`` on the device, not in the
directory given to the runner.  Record layout (little endian), found by inspection on
Kirin XE90 (CANN 9.2.0 runtime, 2026-12-28):

* ``5a5a5a5a | type=10 | u64 host_ts | u32 a, 0, 22, stream, seq, 1, name_len | name\\0``
  one record per kernel launch, ``seq`` is the launch order;
* ``5a5a5a5a | type=5 | u64 host_ts | u64 64 | u32 x, u32 seq<<16 | u64 dev_ts | ...``
  two records per kernel; ``x`` is ``(seq << 5) | 0x11`` for the end record and
  ``(seq << 5)`` for the start record.  ``dev_ts`` is a device timer whose tick is
  calibrated from the wall-clock run time.

usage: hiai_prof_summary.py <file.prof> <run_ms> [top]
"""
import collections
import struct
import sys

MARKER = b"\x5a\x5a\x5a\x5a"

# Kernel name prefixes grouped by the kind of work they do.
GROUPS = [
    ("layout", ("four2five", "five2four", "permute", "transpose", "reshape", "concat", "slice", "pad", "gather", "split", "copy", "cast")),
    ("attention", ("batchmatmul", "softmax")),
    ("conv", ("conv",)),
]


def group_of(name):
    low = name.lower()
    for g, keys in GROUPS:
        if any(k in low for k in keys):
            return g
    return "elementwise/other"


def parse(data):
    launches, events = [], []
    i = 64
    while True:
        j = data.find(MARKER, i)
        if j < 0:
            break
        typ = struct.unpack_from("<I", data, j + 4)[0]
        if typ == 10:
            f = struct.unpack_from("<IIIIIII", data, j + 16)
            name = data[j + 44:j + 44 + f[6]].split(b"\0")[0].decode(errors="replace")
            launches.append((f[4], name))
        elif typ == 5:
            x, seq, dts = struct.unpack_from("<IIQ", data, j + 24)
            events.append((seq >> 16, x, dts))
        i = j + 4
    launches.sort()
    return launches, events


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 64
    data = open(sys.argv[1], "rb").read()
    run_ms = float(sys.argv[2])
    top = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    launches, events = parse(data)
    starts = [e for e in events if not (e[1] & 1)]
    ends = [e for e in events if e[1] & 1]
    if len(starts) != len(ends) or len(starts) != len(launches):
        print("record mismatch: launches %d, start events %d, end events %d" % (len(launches), len(starts), len(ends)))
    n = min(len(launches), len(starts), len(ends))
    starts.sort()
    ends.sort()
    ticks = [max(0, ends[k][2] - starts[k][2]) for k in range(n)]
    total = sum(ticks)
    span = max(e[2] for e in events) - min(e[2] for e in events)
    us_per_tick = run_ms * 1e3 / span if span else 0.0
    print("kernels %d; device-timer span %d ticks = %.1f ms of the %.1f ms run (%.0f%%); %.3f us per tick"
          % (n, span, span * us_per_tick / 1e3, run_ms, 100.0 * span * us_per_tick / 1e3 / run_ms if run_ms else 0, us_per_tick))
    by_name = collections.OrderedDict()
    by_group = collections.defaultdict(lambda: [0, 0])
    rows = []
    for k in range(n):
        name = launches[k][1]
        key = name.split("_")[0] if name.startswith("InstanceNorm") else name
        t = ticks[k]
        rows.append((t, name))
        e = by_name.setdefault(key, [0, 0])
        e[0] += 1
        e[1] += t
        g = by_group[group_of(name)]
        g[0] += 1
        g[1] += t
    print("\nby kind of work:")
    for g, (cnt, t) in sorted(by_group.items(), key=lambda kv: -kv[1][1]):
        print("  %-18s %4d kernels %9.1f ms  %5.1f%%" % (g, cnt, t * us_per_tick / 1e3, 100.0 * t / total if total else 0))
    print("\nby kernel type:")
    for name, (cnt, t) in sorted(by_name.items(), key=lambda kv: -kv[1][1])[:top]:
        print("  %4d x %8.1f us = %8.1f ms  %5.1f%%  %s" % (cnt, t * us_per_tick / cnt, t * us_per_tick / 1e3, 100.0 * t / total if total else 0, name[:70]))
    print("\nslowest single kernels:")
    for t, name in sorted(rows, reverse=True)[:12]:
        print("  %8.1f ms  %s" % (t * us_per_tick / 1e3, name[:80]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
