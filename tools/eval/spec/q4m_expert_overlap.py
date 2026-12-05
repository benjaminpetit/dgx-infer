#!/usr/bin/env python3
"""Qwen4 (qwen4_moe) cross-sequence expert overlap, CPU only (docs/qwen4_concurrency_plan.md section 2).

Reuses the benchmark M1 code (tools/eval/spec/expert_overlap.py) with the Qwen4 geometry (40 layers, 256 experts, top-8)
and a loader for goldens/q4m (run dirs cutlass_a p0..p4 and cutlass_p5 p5: <run>/<prompt>/c0/L%02d.router_topk_ids.npy is [rows, 8]
(prefill rows; p3 / p4 hold their last 64 rows), c1 / c2 the first two decode rows).
Usage: python3 tools/eval/spec/q4m_expert_overlap.py --goldens <dir holding cutlass_a/ and cutlass_p5/> [--json out.json]
Only router_topk_ids.npy and tokens.json are read (copy them from the box with tar over ssh; about 10 MB).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import expert_overlap as eo  # noqa: E402

NL, NE, TOPK = 40, 256, 8
eo.NL, eo.NE, eo.TOPK, eo.MINROWS = NL, NE, TOPK, 32
eo.IM_END = 248046
eo.GROUPS = {"p0": "hello", "p5": "hello", "p1": "code", "p2": "french", "p3": "prose", "p4": "prose"}
eo.NOTHINK = set()
eo.FULL = ["p0", "p1", "p2", "p5"]  # p3 / p4 hold the last 64 rows only
RUNS = {"cutlass_a": ["p0", "p1", "p2", "p3", "p4"], "cutlass_p5": ["p5"]}


def load(root):
    P = {}
    for run, prompts in RUNS.items():
        for p in prompts:
            tj = json.load(open(f"{root}/{run}/{p}/tokens.json"))
            ids = np.stack([np.load(f"{root}/{run}/{p}/c0/L{L:02d}.router_topk_ids.npy") for L in range(NL)]).astype(np.int16)
            dec = [np.stack([np.load(f"{root}/{run}/{p}/{c}/L{L:02d}.router_topk_ids.npy")[0] for L in range(NL)]) for c in ("c1", "c2")]
            n = ids.shape[1]
            P[p] = {"ids": ids, "dec": np.stack(dec, 1).astype(np.int16), "toks": tj["input_ids"][-n:]}
    full = [p for p in P if P[p]["ids"].shape[1] == len(json.load(open(f"{root}/{'cutlass_p5' if p == 'p5' else 'cutlass_a'}/{p}/tokens.json"))["input_ids"])]
    lcp = 0
    while all(len(P[p]["toks"]) > lcp for p in full) and len({P[p]["toks"][lcp] for p in full}) == 1:
        lcp += 1
    for p, d in P.items():
        n = d["ids"].shape[1]
        t = d["toks"]
        end = n - 1 - t[::-1].index(eo.IM_END)  # the template tail starts at the last <|im_end|>
        lo = lcp if p in full else 0
        mask = np.zeros(n, bool)
        mask[lo:end] = True
        d["content"], d["lcp"] = mask, lo
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--draws", type=int, default=6000)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    P = load(a.goldens)
    print("prompts: " + ", ".join(f"{p}[{eo.GROUPS[p]}] rows {d['ids'].shape[1]} content {int(d['content'].sum())} (shared prefix {d['lcp']})" for p, d in P.items()))
    res = {}
    sr = eo.seqrho(P, range(2, 9))
    print("\n== same-sequence union per layer and rho(T) (all rows of p0 p1 p2 p5, last 64 of p3 p4)")
    for T, v in sr.items():
        print(f"T={T} union {v['union']:.2f} rho {v['rho']:.3f}   " + " ".join(f"{p}:{r:.2f}" for p, r in v["per_prompt"].items()))
    res["same_seq"] = {str(T): {"union": v["union"], "rho": v["rho"]} for T, v in sr.items()}

    rows_all = eo.pools(P)
    gcount = {}
    for p, r in rows_all.items():
        gcount[eo.GROUPS[p]] = gcount.get(eo.GROUPS[p], 0) + r.shape[1]
    small = {g for g, n in gcount.items() if n < eo.MINROWS}
    rows = {p: r for p, r in rows_all.items() if eo.GROUPS[p] not in small}
    print(f"\ncontent rows per group {gcount}; excluded (< {eo.MINROWS} rows): {sorted(small)}")
    res["group_rows"] = gcount
    f, nrows = eo.freq(rows)
    Rx = eo.rho_x(P, rows, a.boot)
    print(f"== rho_x over {nrows} content rows: pooled {Rx['pooled']:.4f}, equal weight per group pair {Rx['equal']:.4f}, "
          f"bootstrap 95% CI {Rx['ci'][0]:.4f}-{Rx['ci'][1]:.4f}; uniform {TOPK / NE:.4f}; ratio {Rx['pooled'] / (TOPK / NE):.2f}x")
    for g, v in Rx["groups"].items():
        print(f"  {g:16s} {v:.4f} ({Rx['pairs_n'][g]} row pairs)")
    pl = np.array(Rx["per_layer_equal"])
    print("  per layer min %.3f max %.3f; layers 0-9 %.3f 10-19 %.3f 20-29 %.3f 30-39 %.3f" % (pl.min(), pl.max(), *[pl[i:i + 10].mean() for i in (0, 10, 20, 30)]))
    res["rho_x"] = {"pooled": Rx["pooled"], "equal": Rx["equal"], "ci": Rx["ci"], "groups": Rx["groups"], "per_layer_equal": Rx["per_layer_equal"]}
    toks = eo.pool_tokens(P)
    toks = {p: t for p, t in toks.items() if eo.GROUPS[p] not in small}
    ts = eo.token_split(rows, toks)
    print("  same input token pairs %.3f (%.1f%% of pairs), different tokens %.3f" % (ts["same_token"], 100 * ts["frac_same"], ts["diff_token"]))
    res["token_split"] = ts
    rows_t = {p: r for p, r in eo.pools(P, include_template=True).items() if eo.GROUPS[p] not in small}
    Rt = eo.rho_x(P, rows_t, 20)
    print(f"  including template tail rows: pooled {Rt['pooled']:.4f}")

    Rs, Ts = (1, 2, 3, 4), (1, 2, 3, 4, 8)
    Ut = eo.U_table(rows, Rs, Ts, a.draws)
    print("\n== U(R, T): distinct experts per layer for R sequences x T consecutive rows (mean over layers)")
    print("R x T (rows) | distinct | mixed | same prompt far apart | uniform indep | indep, measured popularity")
    tab = {}
    for R in Rs:
        for T in Ts:
            if R * T > 16:
                continue
            g = lambda m: float(Ut[(m, R, T)].mean()) if (m, R, T) in Ut else None
            n = R * T
            row = {"distinct": g("distinct"), "mixed": g("mixed"), "same": g("same"), "uniform": eo.bound_uniform(n), "skew": eo.bound_skew(f, n)}
            tab[f"{R}x{T}"] = row
            fmt = lambda x: "   -  " if x is None else f"{x:6.1f}"
            print(f"{R} x {T} ({n:2d})   | {fmt(row['distinct'])} | {fmt(row['mixed'])} | {fmt(row['same'])} | {row['uniform']:6.1f} | {row['skew']:6.1f}")
    res["U"] = tab
    hot = eo.overlap_in_hot(rows, f, (8, 16, 32, 64))
    print("\n== hot experts: H, routing mass in them, share of cross-group overlap (pooled hot set / third-group hot set), rho_x with third-group hot set removed")
    srt = np.sort(f, axis=1)[:, ::-1] / TOPK
    for H, v in hot.items():
        print(f"  H={H:3d} mass {srt[:, :H].sum(1).mean():.3f} uniform {H / NE:.3f} overlap share {v['hot_share_of_overlap']:.2f} / {v['third_group_share']:.2f} rho_cold {v['rho_cold_third']:.4f}")
    res["hot"] = {str(H): v for H, v in hot.items()}
    print(f"  experts never routed to in {nrows} rows (per layer mean): {float((f == 0).sum(1).mean()):.1f} of {NE}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
