#!/usr/bin/env python3
"""Tables of q4m_mtpk_bench.py results (median tok/s per prompt, mode and configuration, the paired change against --ref, mean tok per cycle and rows per cycle).
usage: q4m_mtpk_cmp.py FILE.json [FILE2.json ...] [--ref auto_old]
Pairing: run r of every configuration used seed 100 + r on the same prompt, in the same process, rotated order; the paired change is the median over reps of
tok/s(cfg, r) / tok/s(ref, r) - 1."""
import json
import statistics
import sys


def main():
    args = sys.argv[1:]
    ref = "auto_old"
    if "--ref" in args:
        i = args.index("--ref")
        ref = args[i + 1]
        del args[i:i + 2]
    rows = []
    for f in args:
        rows += json.load(open(f))["rows"]
    cfgs = []
    for r in rows:
        if r["cfg"] not in cfgs:
            cfgs.append(r["cfg"])
    for mode in ("greedy", "sampled"):
        print(f"\n### {mode} (tok/s median of reps; paired change vs {ref} in brackets; tok/cycle)")
        print("| prompt | P | " + " | ".join(cfgs) + " |")
        print("|---|---:|" + "---:|" * len(cfgs))
        tot = {c: [] for c in cfgs}
        for p in dict.fromkeys(r["prompt"] for r in rows if r["mode"] == mode):
            rs = {r["cfg"]: r for r in rows if r["prompt"] == p and r["mode"] == mode}
            if ref not in rs:
                continue
            cells = []
            for c in cfgs:
                if c not in rs:
                    cells.append("-")
                    continue
                pr = [a / b - 1 for a, b in zip(rs[c]["runs"], rs[ref]["runs"])]
                d = statistics.median(pr)
                tot[c].append(d)
                cells.append(f"{rs[c]['tok_s']:.1f} ({d * 100:+.1f}%) {rs[c]['tok_per_cycle']:.2f}" if c != ref else f"{rs[c]['tok_s']:.1f} {rs[c]['tok_per_cycle']:.2f}")
            print(f"| {p} | {rs[ref]['P']} | " + " | ".join(cells) + " |")
        print("| mean paired change | | " + " | ".join(f"{statistics.mean(tot[c]) * 100:+.1f}%" if tot[c] else "-" for c in cfgs) + " |")


if __name__ == "__main__":
    main()
