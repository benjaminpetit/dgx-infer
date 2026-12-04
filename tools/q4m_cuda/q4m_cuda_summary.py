#!/usr/bin/env python3
"""Per-check summary of a gates json (q4m_cuda_gates.py / q4m_gates.py output): n, failures, median and max rel-rms per check kind,
split into the exactly teacher-forced prompts (p0 p1 p2 p5) and the hybrid ones (p3 p4). Pure python (no numpy).
usage: q4m_cuda_summary.py GATES.json [OTHER.json ...]"""
import json
import re
import statistics
import sys
from collections import defaultdict


def kind(name):
    n = re.sub(r"^p\d\.", "", name)
    n = re.sub(r"^acc\.", "acc.", n)
    n = re.sub(r"L\d+\.", "", n) if not n.startswith("acc.") else re.sub(r"L\d+\.", "", n)
    return n


def summarize(path, prompts):
    d = json.load(open(path))
    agg = defaultdict(list)
    for x in d["results"]:
        m = re.match(r"^(p\d)\.", x["name"])
        if not m or m.group(1) not in prompts:
            continue
        agg[kind(x["name"])].append(x)
    out = {}
    for k, v in agg.items():
        vals = [x["rr"] for x in v if "rr" in x]
        fr = [x["frac"] for x in v if "frac" in x]
        ex = [x["exact"] for x in v if "exact" in x]
        out[k] = dict(n=len(v), fail=sum(1 for x in v if not x["ok"]), median=statistics.median(vals) if vals else None,
                      max=max(vals) if vals else None, frac_min=min(fr) if fr else None, exact_mean=statistics.mean(ex) if ex else None)
    return out


def main():
    for path in sys.argv[1:]:
        for label, prompts in (("exact teacher-forced (p0 p1 p2 p5)", {"p0", "p1", "p2", "p5"}), ("hybrid-context (p3 p4)", {"p3", "p4"})):
            s = summarize(path, prompts)
            if not s:
                continue
            print(f"== {path}  {label}")
            for k in sorted(s):
                v = s[k]
                med = "-" if v["median"] is None else f"{v['median']:.2e}"
                mx = "-" if v["max"] is None else f"{v['max']:.2e}"
                extra = "" if v["exact_mean"] is None else f" exact_sets={v['exact_mean']:.4f}"
                print(f"  {k:34s} n={v['n']:4d} fail={v['fail']:4d} median={med:>9s} max={mx:>9s}{extra}")


if __name__ == "__main__":
    main()
