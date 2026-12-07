#!/usr/bin/env python3
"""SH2: compare the token dumps of two sh2_w.sh runs (screening off vs on). usage: sh2_cmp.py A.json B.json  (exit 1 on any difference)"""
import json
import sys

a, b = (json.load(open(f)) for f in sys.argv[1:3])
a, b = a.get("greedy", a), b.get("greedy", b)
bad = [k for k in a if a[k] != b.get(k)]
n = sum(len(v) for v in a.values() if isinstance(v, list))
print(f"{len(a) - len(bad)}/{len(a)} sequences identical ({n} tokens); keys only in one: {len(set(a) ^ set(b))}")
for k in bad[:10]:
    print("DIFF", k)
sys.exit(1 if bad or set(a) != set(b) else 0)
