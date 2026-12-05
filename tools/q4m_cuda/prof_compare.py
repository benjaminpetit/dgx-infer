#!/usr/bin/env python3
"""Side-by-side table of the per-role critical-path time of several reports written by prof_nsys_report.py --json. Only the phases listed in --phase are
summed per role (default: step, verify). usage: prof_compare.py LABEL=report.json [LABEL=report.json ...] [--phase step,verify]"""
import argparse
import collections
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+")
    ap.add_argument("--phase", default="step,verify")
    a = ap.parse_args()
    ph = set(a.phase.split(","))
    cols = []
    for it in a.items:
        lab, f = it.split("=")
        j = json.load(open(f))
        d = collections.defaultdict(lambda: [0.0, 0.0])
        for r in j["roles"]:
            if r["phase"] in ph:
                d[r["role"]][0] += r["us_step"]
                d[r["role"]][1] += r["n_step"]
        cols.append((lab, d, j["median"]))
    roles = sorted({r for _, d, _ in cols for r in d}, key=lambda r: -max(d[r][0] for _, d, _ in cols if r in d))
    print(f"{'role':36s}" + "".join(f"{lab:>14s}" for lab, _, _ in cols))
    for r in roles:
        print(f"{r:36s}" + "".join(f"{d[r][0]:11.0f}us{'' if r not in d else ''}" if r in d else f"{'-':>13s}" for _, d, _ in cols) + "   n=" + "/".join(f"{d[r][1]:.0f}" if r in d else "-" for _, d, _ in cols))
    print(f"{'sum of listed roles':36s}" + "".join(f"{sum(v[0] for v in d.values()):11.0f}us" for _, d, _ in cols))
    print(f"{'step wall (all phases)':36s}" + "".join(f"{m['wall_us']:11.0f}us" for _, _, m in cols))


if __name__ == "__main__":
    main()
