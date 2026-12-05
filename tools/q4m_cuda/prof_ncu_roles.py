#!/usr/bin/env python3
"""Aggregate ncu reports per ROLE (same role names as prof_nsys_report.py) and combine them with the nsys time per launch of the same role:
bytes (ncu: L2 fills from memory + memory writes, cold) / time (nsys, graph, real run). usage:
prof_ncu_roles.py --nsys prof/rep/spec.2.json --phase verify REP [REP ...] [--ideal-bw 238.4]
The first kernel of a window can lack its predecessor, so the role of a GEMV at a window edge may fall back to 'GEMV other' (dropped from the table)."""
import argparse
import collections
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prof_ncu_report as nr  # noqa: E402
import prof_nsys_report as nsr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reps", nargs="+")
    ap.add_argument("--nsys", default="")
    ap.add_argument("--phase", default="verify")
    ap.add_argument("--ideal-bw", type=float, default=238.4)
    ap.add_argument("--skip-first", type=int, default=0)
    a = ap.parse_args()
    nsys_t = {}
    if a.nsys:
        for r in json.load(open(a.nsys))["roles"]:
            if r["phase"] == a.phase or a.phase == "step" and r["phase"] == "step":
                nsys_t[r["role"]] = r["us_launch"], r["dur_launch"]
    acc = collections.defaultdict(list)
    for rep in a.reps:
        rows = [nr.summarise(d) for d in nr.load(rep)]
        names = [r["name"].replace("(int)", "").replace("(bool)", "") for r in rows]
        # same short-name convention as the nsys script
        sh = [nsr.short(n) if "<" in n else n for n in names]
        rl = nsr.roles(sh)
        for r, ro in zip(rows, rl):
            r["role"] = ro
            acc[ro].append(r)
    print(f"{'role':34s} {'n':>3s} {'rd MB':>7s} {'wr MB':>6s} {'ncu us':>7s} {'ncu GB/s':>8s} {'nsys us':>8s} {'GB/s@nsys':>9s} {'%B':>5s} {'L2hit':>5s} {'occ/theo %':>10s} {'grid x blk':>11s} {'reg':>4s} {'waves':>5s}  top stalls")
    for ro, lst in sorted(acc.items(), key=lambda kv: -sum(x["rd_mb"] for x in kv[1])):
        n = len(lst)
        m = lambda k: sum((x[k] or 0) for x in lst) / n  # noqa: E731
        rd, wr, du = m("rd_mb"), m("wr_mb"), m("dur_us")
        tn = nsys_t.get(ro, (0, 0))[0]
        gb = (rd + wr) / tn * 1e3 if tn else 0
        gbn = (rd + wr) / du * 1e3 if du else 0
        st = collections.Counter()
        for x in lst:
            for k, v in x["stalls"]:
                st[k] += v / n
        top = " ".join(f"{k}:{v:.0f}" for k, v in st.most_common(3))
        g = lst[0]
        print(f"{ro[:34]:34s} {n:3d} {rd:7.2f} {wr:6.2f} {du:7.1f} {gbn * 1e0:8.0f} {tn:8.1f} {gb:9.0f} {100 * gb / a.ideal_bw:5.0f} {m('hit'):5.0f} {m('occ'):5.1f}/{m('occ_theo'):<4.0f} "
              f"{g['grid'] + 'x' + g['block']:>11s} {g['regs']:>4s} {m('waves'):5.2f}  {top}")


if __name__ == "__main__":
    main()
