#!/bin/bash
# Compare device probe outputs with references by index (both in node order).
cd ${1:-/home/w/cann92/work/probe} || exit 1
/home/w/cann92/venv310/bin/python - <<'EOF'
import numpy as np
nodes = [l.strip() for l in open('probe.nodes') if l.strip()]
for i, node in enumerate(nodes):
    try:
        a = np.fromfile('ref.%d.bin' % i, np.float32); b = np.fromfile('probe.%d.bin' % i, np.float32)
    except IOError as e:
        print('probe[%d] %s: %s' % (i, node[-50:], e)); continue
    if a.size != b.size:
        print('%-48s size mismatch ref %d dev %d' % (node[-48:], a.size, b.size)); continue
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    ok = np.isfinite(a64) & np.isfinite(b64)
    print('%-48s cos %.6f  maxdiff %.4f  mean|d| %.5f  ref[%.2f..%.2f] dev[%.2f..%.2f]' % (node[-48:], float(a64[ok] @ b64[ok] / (np.linalg.norm(a64[ok]) * np.linalg.norm(b64[ok]) + 1e-30)), float(np.abs(a64[ok]-b64[ok]).max()), float(np.abs(a64[ok]-b64[ok]).mean()), a64.min(), a64.max(), b64.min(), b64.max()))
EOF