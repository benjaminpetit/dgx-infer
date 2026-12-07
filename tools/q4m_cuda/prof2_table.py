#!/usr/bin/env python3
"""Join ncu bytes / occupancy / stalls (ncu json from prof_ncu_report.py) with nsys per-role times (prof2_nsys_df.py json) -> kernel-class table and byte floor.
usage: prof2_table.py NSYS_JSON ncu_a.json ncu_b.json ncu_moe.json [--ncu-qsa ncu_q.json] [--B 234.0]"""
import argparse, collections, json, re, statistics, sys
sys.path.insert(0, "/src/tools/q4m_cuda") if False else None
import importlib.util, os
spec = importlib.util.spec_from_file_location("nd", os.path.join(os.path.dirname(os.path.abspath(__file__)), "prof2_nsys_df.py")); nd = importlib.util.module_from_spec(spec); spec.loader.exec_module(nd)

def pg(r):
    g = r["grid"].replace(",", ""); return int(g)

def roles_for(rows, arg_first_is_verify=True):
    ks = []
    for r in rows:
        nm = r["name"].replace("<unnamed>::", "")
        ks.append((0, 0, nd.short(nm + "(") if "(" not in nm else nd.short(nm), 1, pg(r), 1, 0, 0))
    ph, rl = nd.classify(ks)
    return ph, rl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nsys"); ap.add_argument("ncu", nargs="+"); ap.add_argument("--B", type=float, default=234.0); ap.add_argument("--qsa", default="")
    a = ap.parse_args()
    ns = json.load(open(a.nsys))
    nroles = ns["roles"]["all"]
    agg = collections.defaultdict(list)
    for f in a.ncu:
        rows = json.load(open(f))
        if "moe" in f:
            ph, rl = ["verify"] * len(rows), ["MoE gate/up" if "gate_up" in r["name"] else "MoE down+combine" for r in rows]
        else:
            ph, rl = roles_for(rows)
        for p, r, x in zip(ph, rl, rows):
            agg[(p, r)].append(x)
    if a.qsa:
        for x in json.load(open(a.qsa)):
            pass
    out = []
    for key, v in nroles.items():
        p, r = key.split("|")
        xs = agg.get((p, r), [])
        if not xs:
            # fallback to any phase with same role
            for (p2, r2), v2 in agg.items():
                if r2 == r: xs = v2; break
        row = dict(phase=p, role=r, n=v["n"], ms=v["ms"], us=v["ms"] * 1e3 / max(v["n"], 1e-9), ninst=len(xs))
        if xs:
            row.update(mb=statistics.mean(x["rd_mb"] for x in xs), grid=xs[0]["grid"] + "x" + xs[0]["block"], regs=xs[0]["regs"], waves=xs[0]["waves"],
                       occ=statistics.mean(x["occ"] for x in xs if x["occ"] is not None), occt=xs[0]["occ_theo"], hit=statistics.mean(x["hit"] for x in xs if x["hit"] is not None))
            st = collections.defaultdict(list)
            for x in xs:
                for k, pc in x["stalls"]: st[k].append(pc)
            tops = sorted(((statistics.mean(l), k) for k, l in st.items() if len(l) >= len(xs) / 3), reverse=True)[:3]
            row["stalls"] = " ".join(f"{k}:{m:.0f}" for m, k in tops)
            row["floor_us"] = row["mb"] * 1e6 / (a.B * 1e9) * 1e6 if False else row["mb"] / a.B * 1e3
        out.append(row)
    out.sort(key=lambda r: -r["ms"])
    tot = sum(r["ms"] for r in out); fl = 0
    print(f"{'phase':20s} {'role':34s} {'n':>5s} {'ms':>7s} {'%':>5s} {'us/l':>7s} {'MB':>7s} {'floor us':>8s} {'%B':>5s} {'grid x blk':>12s} {'reg':>4s} {'waves':>5s} {'occ/max':>8s} stalls")
    for r in out:
        flo = r.get("floor_us"); fl += (flo or 0) * r["n"] / 1e3
        pb = f"{100 * flo / r['us']:5.0f}" if flo else "     "
        print(f"{r['phase'][:20]:20s} {r['role'][:34]:34s} {r['n']:5.1f} {r['ms']:7.3f} {100 * r['ms'] / tot:5.1f} {r['us']:7.1f} {r.get('mb', 0):7.2f} {(flo or 0):8.1f} {pb} {r.get('grid', ''):>12s} {r.get('regs', ''):>4s} {r.get('waves') or 0:5.2f} {r.get('occ', 0):4.1f}/{r.get('occt') or 0:<3.0f} {r.get('stalls', '')}")
    print(f"TOTAL critical-path {tot:.3f} ms, byte floor (rows with ncu bytes) {fl:.3f} ms at B={a.B}")
    json.dump(out, open(a.nsys.replace(".json", "_table.json"), "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
