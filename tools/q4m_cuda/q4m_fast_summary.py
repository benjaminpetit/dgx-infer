#!/usr/bin/env python3
"""Summarise the Q3 gate / bench JSON (build/q4m/q3/*.json) as markdown tables for docs/qwen4_results.md.
usage: q4m_fast_summary.py --dir build/q4m/q3"""
import argparse
import collections
import json
import os
import re


def stage(n):
    return re.sub(r"^(p\d|synth\d+)(\.s\d)?\.L\d\d\.(iso|chain)\.", "", n)


def mode(n):
    return "iso" if ".iso." in n else ("chain" if ".chain." in n else "other")


def table(results, which):
    agg = collections.OrderedDict()
    for x in results:
        if mode(x["name"]) != which:
            continue
        k = stage(x["name"])
        a = agg.setdefault(k, dict(n=0, fail=0, bit=1.0, ulp1=1.0, rr=0.0, rule=x.get("rule", ""), p999=0, hc=0))
        a["n"] += 1
        a["fail"] += 0 if x["ok"] else 1
        if "bit" in x:
            a["bit"] = min(a["bit"], x["bit"])
            a["ulp1"] = min(a["ulp1"], x["ulp1"])
            a["rr"] = max(a["rr"], x["rr"])
            if "hc.block_input" in k or "hc.lowrank" in k:
                a["hc"] += 1
                a["p999"] += 1 if x["ulp1"] >= 0.999 else 0
    out = ["| stage | rows | fail | min bit-equal | min within-1-ulp | max rr | rule |", "|---|---|---|---|---|---|---|"]
    for k, a in sorted(agg.items()):
        extra = f" (at 0.999: {a['p999']}/{a['hc']} pass)" if a["hc"] else ""
        out.append(f"| {k} | {a['n']} | {a['fail']} | {a['bit']:.4f} | {a['ulp1']:.4f} | {a['rr']:.1e} | {a['rule']}{extra} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="build/q4m/q3")
    a = ap.parse_args()
    for name in ("fast_bf16", "fast_fp8"):
        p = os.path.join(a.dir, name + ".json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        r = d["results"]
        print(f"## {name}: {len(r)} checks, {sum(1 for x in r if not x['ok'])} failing")
        for m in ("iso", "chain"):
            rows = [x for x in r if mode(x["name"]) == m]
            print(f"\n### {m}: {len(rows)} rows, {sum(1 for x in rows if not x['ok'])} failing\n")
            print(table(r, m))
        for x in r:
            if x["name"].startswith(("parity", "e2e")):
                print(x)
        print("\n#### e2e\n")
        for k, v in d["out"].items():
            s = v["summary"]
            print(f"| {k} | {s['top1']:.4f} | {s['mean_abs_dlp']:.4f} | {s['mean_kl']:.4f} | {s['p95_kl']:.3f} |")
    p = os.path.join(a.dir, "bench.json")
    if os.path.exists(p):
        d = json.load(open(p))
        print("\n## bench\n")
        for c, v in d["decode"].items():
            for var, m in v.items():
                print(f"| {c} | {var} | {m['median_ms']:.3f} | {m['p90_ms']:.3f} | {m['tok_s']:.2f} |")
        for k, v in d["kernels"].items():
            print(f"| {k} | {v['us']:.1f} | {v['bytes'] / 1e6:.2f} | {v['gbs']:.1f} | {v.get('pct_B', 0):.1f} |")


if __name__ == "__main__":
    main()
