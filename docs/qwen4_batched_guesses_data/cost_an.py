#!/usr/bin/env python3
"""Pool bg_measure.py cost / ctx JSON: per (mode, nseq, kmax[, ctx]) mean ms per cycle, tokens per cycle, aggregate tok/s, pooled acceptance."""
import json
import sys
from collections import defaultdict

for path in sys.argv[1:]:
    d = json.load(open(path))
    g = defaultdict(list)
    for r in d["rows"]:
        g[(r.get("ctx", 0), r["mode"], r["nseq"], r["kmax"])].append(r)
    print(f"## {path}  prompts {d.get('prompts')}")
    print("| ctx | mode | seqs | K max | rows / seq | ms / cycle | tok / cycle | agg tok/s | per seq tok/s | alpha1 | alpha2 cond | alpha3 cond | greedy == solo | runs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(g):
        rs = g[key]
        ms = sum(r["ms_mean"] * r["cycles"] for r in rs) / sum(r["cycles"] for r in rs)
        tpc = sum(r["tok_per_cycle"] * r["cycles"] for r in rs) / sum(r["cycles"] for r in rs)
        acc = [0, 0, 0]
        tr = [0, 0, 0]
        rows = []
        for r in rs:
            for s in r["per_seq"]:
                for i in range(3):
                    acc[i] += s["acc"][i]
                    tr[i] += s["tries"][i]
                rows.append(s["rows"])
        al = [acc[i] / tr[i] if tr[i] else float("nan") for i in range(3)]
        eq = set(r["equal_solo"] for r in rs)
        print(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {sum(rows) / len(rows):.2f} | {ms:.2f} | {tpc:.2f} | {tpc / ms * 1000:.1f} | {tpc / ms * 1000 / key[2]:.1f} | "
              f"{al[0]:.3f} | {al[1]:.3f} | {al[2]:.3f} | {'/'.join(str(x) for x in eq)} | {len(rs)} |")
