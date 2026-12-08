#!/usr/bin/env python3
"""P2.0 analysis of the PLD shadow dumps of SAMPLED requests drafted by the MTP (docs/qwen4_pld2_plan.md section 3 / 6; shadow format of csrc/engine_q4m/pld_shadow.hpp, magic "PLD2":
records of 12 int32 = pos, n_emit, drafter, rows, n, L, m, a, cls, dist, ms (float32), live). Runs in a throwaway CPU container (numpy + the server tokenizer), like pld_analyze.py:
  docker run --rm --entrypoint python3 -v MODEL:/model:ro -v REPO:/src -v DUMPS:/dumps:ro -w /src dgxi:q4m tools/q4m_dflash/pld2_analyze.py --model /model --out /dumps/p2.json NAME=dir ...

What it reports, per request class (think / prose / code / edit / bash / toolother) and for the thinking on / off halves:
  * hit statistics at the REAL MTP cycle starts: for every L bucket the mean number of drafts the PLD proposal would have accepted (a = longest common prefix of the proposal with the tokens that
    were really emitted afterwards; for a sampled request this is a faithful realisation of the one-hot acceptance: the emitted sample equals the copied draft with probability p(d)) next to
    the tokens the MTP cycle really emitted at that very cycle start (measured ms of those cycles included);
  * the walk: the request is replayed from its first cycle; at every position the rule (L >= thr, width m'(L), fp2 valve) decides PLD (emits min(a, m') + 1, costs C_P(m', ctx)) or the
    measured MTP cycles of the same request near that position (resampled within +-W tokens: emitted tokens and measured engine ms). Gain = tokens/ms with the rule over without.
Cost model of a PLD cycle on the MTP (docs/qwen4_pld2_plan.md 1.3, constants overridable from the P2.0 microbench): base 17.6 + 0.2 sampled + 0.035 ms per 1K tokens of context,
lm 0.574, m rows of (row 2.3 + 0.015 per 1K context) and Kt - 1 = 1 chain step (0.83 + lm)."""
import argparse
import bisect
import collections
import glob
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pld_analyze as pa  # noqa: E402

CL = pa.CL
W = 48


def load(path):
    h = np.fromfile(path, dtype=np.int32, count=8)
    assert h[0] in (0x31444C50, 0x32444C50), path
    plen, nout, ncyc, sampled = int(h[1]), int(h[2]), int(h[3]), int(h[4])
    d = np.fromfile(path, dtype=np.int32, offset=32)
    toks = d[:plen + nout].astype(np.int64)
    w = 12 if h[0] == 0x32444C50 else 10
    recs = d[plen + nout:].reshape(ncyc, w)
    ms = recs[:, 10].view(np.float32).copy() if w == 12 else np.full(ncyc, -1.0, np.float32)
    live = recs[:, 11].copy() if w == 12 else np.zeros(ncyc, np.int32)
    return dict(plen=plen, nout=nout, sampled=sampled, id=int(h[6]), toks=toks, recs=recs[:, :10], ms=ms, live=live, path=path)


class Cost:
    def __init__(self, a):
        self.base, self.samp, self.lm, self.row, self.chain = a.base, a.samp, a.lm, a.row, a.chain
        self.kbase, self.krow = a.kbase, a.krow

    def pld(self, m, ctx):
        k = ctx / 1000.0
        return self.base + self.samp + self.kbase * k + self.lm + m * (self.row + self.krow * k) + (self.chain + self.lm)

    def mtp(self, rows, ctx):  # measured cycles have their own ms; this is only the fall-back
        k = ctx / 1000.0
        K = max(rows - 1, 0)
        return self.base + self.samp + self.kbase * k + self.lm + K * (self.row + self.krow * k + self.chain + self.lm)


def walk(rq, cost, thr_fn, cap_fn, fp2, rnd, base):
    """returns per-class [tokens, ms, cycles, pld cycles, pld tokens]"""
    recs, ms = rq["recs"], rq["ms"]
    sel = [i for i in range(len(recs)) if recs[i][2] == 0 and recs[i][1] > 0 and ms[i] > 0]
    if not sel:
        return None
    starts = [int(recs[i][0]) for i in sel]
    dn = [int(recs[i][1]) for i in sel]
    dms = [float(ms[i]) for i in sel]
    nsel, L, m, a, _ = rq["pl"]
    mm, LL, aa = m.tolist(), L.tolist(), a.tolist()
    cls = rq["cls"]
    N, plen = len(rq["toks"]), rq["plen"]
    acc = [[0.0, 0.0, 0, 0, 0] for _ in CL]
    h = plen + 1
    streak = 0
    ns = len(starts)
    while h < N:
        i = h - 1
        rem = N - h
        c = cls[h]
        need = max(thr_fn(LL[i]), 24) if (fp2 and streak >= 2) else thr_fn(LL[i])
        use = (not base) and mm[i] >= 1 and LL[i] >= need and cap_fn(LL[i]) >= 1
        if use:
            mp = min(mm[i], cap_fn(LL[i]))
            ap = min(aa[i], mp)
            adv = min(ap + 1, rem)
            t = cost.pld(mp, h)
            streak = streak + 1 if ap == 0 else 0
            r = acc[c]
            r[3] += 1
            r[4] += adv
        else:
            lo = bisect.bisect_left(starts, h - W)
            hi = bisect.bisect_right(starts, h + W)
            k = lo + int(rnd.random() * (hi - lo)) if hi > lo else min(max(bisect.bisect_left(starts, h), 0), ns - 1)
            adv = min(dn[k], rem)
            t = dms[k]
            r = acc[c]
        r[0] += adv
        r[1] += t
        r[2] += 1
        h += max(adv, 1)
    return acc


def rules():
    R = {}
    for thr in (6, 8, 10, 12, 16):
        for m in (3, 5, 7):
            R[f"L{thr}_m{m}"] = (lambda L, t=thr: t, lambda L, m=m: m)
    # width table: narrow below L12
    for thr in (8, 10):
        R[f"L{thr}_m3_below12_m7_above"] = (lambda L, t=thr: t, lambda L: 3 if L < 12 else 7)
        R[f"L{thr}_m4_below12_m7_above"] = (lambda L, t=thr: t, lambda L: 4 if L < 12 else 7)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--base", type=float, default=17.6)
    ap.add_argument("--samp", type=float, default=0.2)
    ap.add_argument("--lm", type=float, default=0.574)
    ap.add_argument("--row", type=float, default=2.3)
    ap.add_argument("--chain", type=float, default=0.83)
    ap.add_argument("--kbase", type=float, default=0.035)
    ap.add_argument("--krow", type=float, default=0.015)
    ap.add_argument("sets", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, "/src")
    from server.tokenizer_q4m import Tok4
    tk = Tok4(a.model)
    cost = Cost(a)
    name_cache = {}
    result = dict(cost=vars(a) | {"sets": None}, sets={})
    R = rules()
    for spec in a.sets:
        name, _, dirs = spec.partition("=") if "=" in spec else (os.path.basename(spec.rstrip("/")), "", spec)
        files = sorted(f for d in dirs.split(",") for f in glob.glob(os.path.join(d, "req*.pld")))
        groups = collections.defaultdict(list)
        nb = ns = 0
        for f in files:
            rq = load(f)
            if rq["nout"] < 8 or len(rq["recs"]) == 0 or not rq["sampled"]:
                continue
            rq["pl"] = pa.lookup_all(rq["toks"])
            rq["cls"] = pa.classes(rq, tk, name_cache)
            think0 = 0
            for tok in reversed(rq["toks"][max(0, rq["plen"] - 16):rq["plen"]].tolist()):
                if tok == pa.THINK_O:
                    think0 = 1
                    break
                if tok == pa.THINK_C:
                    break
            rq["think0"] = think0
            ns += int((rq["recs"][:, 2] == 0).sum())
            nb += int((rq["recs"][:, 2] == 2).sum())
            groups[think0].append(rq)
        allr = [r for rs in groups.values() for r in rs]
        if len(groups) > 1:
            groups[2] = allr
        res = dict(files=len(files), solo_cycles=ns, batched_cycles=nb, groups={})
        for th, rqs in sorted(groups.items()):
            res["groups"][("nothink", "think", "all")[th]] = analyse(rqs, cost, R, a.seeds)
        result["sets"][name] = res
        g = res["groups"].get("all") or next(iter(res["groups"].values()))
        print(f"== {name}: {len(files)} dumps, solo MTP cycles {ns}, batched cycles {nb}")
        for rn, d in g["rules"].items():
            print(f"   {rn:28s} all {100 * d['all']['gain']:+6.1f} %  " + "  ".join(f"{k} {100 * v['gain']:+5.1f}" for k, v in d.items() if k != "all" and v.get("gain") is not None))
    json.dump(result, open(a.out, "w"), indent=1)


def analyse(rqs, cost, R, seeds):
    nc = len(CL)
    out = dict(requests=len(rqs), out_tokens=int(sum(r["nout"] for r in rqs)))
    # hit statistics at real MTP solo cycle starts
    bk = [(6, 8), (8, 10), (10, 12), (12, 16), (16, 99)]
    stats = {}
    for c in list(range(nc)) + ["all"]:
        stats[c] = {f"L{lo}-{hi - 1}": dict(n=0, a=0.0, a0=0, full=0, mtp_emit=0.0, mtp_ms=0.0, m=0.0) for lo, hi in bk}
        stats[c]["cycles"] = 0
        stats[c]["tokens"] = 0
        stats[c]["ms"] = 0.0
    for rq in rqs:
        nsel, L, m, aa, _ = rq["pl"]
        cls = rq["cls"]
        for i in range(len(rq["recs"])):
            r = rq["recs"][i]
            if r[2] != 0 or r[1] <= 0 or rq["ms"][i] <= 0:
                continue
            h = int(r[0])
            ii = h - 1
            for c in (cls[h], "all"):
                s = stats[c]
                s["cycles"] += 1
                s["tokens"] += int(r[1])
                s["ms"] += float(rq["ms"][i])
                if m[ii] >= 1:
                    for lo, hi in bk:
                        if lo <= L[ii] < hi:
                            b = s[f"L{lo}-{hi - 1}"]
                            b["n"] += 1
                            b["a"] += min(int(aa[ii]), int(m[ii]))
                            b["a0"] += int(aa[ii]) == 0
                            b["full"] += int(aa[ii]) >= int(m[ii])
                            b["m"] += int(m[ii])
                            b["mtp_emit"] += int(r[1])
                            b["mtp_ms"] += float(rq["ms"][i])
    tab = {}
    for c, s in stats.items():
        nm = c if c == "all" else CL[c]
        row = dict(cycles=s["cycles"], tokens=s["tokens"], mtp_tok_per_cycle=s["tokens"] / s["cycles"] if s["cycles"] else None, mtp_ms_per_cycle=s["ms"] / s["cycles"] if s["cycles"] else None)
        for k, b in s.items():
            if isinstance(b, dict):
                n = b["n"]
                row[k] = dict(n=n, hit_rate=n / s["cycles"] if s["cycles"] else None, mean_a=b["a"] / n if n else None, a0=b["a0"] / n if n else None, full=b["full"] / n if n else None,
                              mean_m=b["m"] / n if n else None, mtp_emit_same_cycles=b["mtp_emit"] / n if n else None, mtp_ms_same_cycles=b["mtp_ms"] / n if n else None)
        tab[nm] = row
    out["stats"] = tab
    # walks
    res = {}
    pols = [("base", None, None, True, False)] + [(rn, f[0], f[1], False, True) for rn, f in R.items()]
    for pn, thr_fn, cap_fn, base, fp2 in pols:
        acc = [[0.0, 0.0, 0, 0, 0] for _ in range(nc)]
        for s in range(seeds):
            for qi, rq in enumerate(rqs):
                rnd = random.Random(s * 100003 + qi)
                r = walk(rq, cost, thr_fn or (lambda L: 99), cap_fn or (lambda L: 0), fp2, rnd, base)
                if r is None:
                    continue
                for c in range(nc):
                    for k in range(5):
                        acc[c][k] += r[c][k] / seeds
        res[pn] = acc
    b = res["base"]
    pr = {}
    for pn, acc in res.items():
        if pn == "base":
            continue
        d = {}
        tt, tm = sum(x[0] for x in acc), sum(x[1] for x in acc)
        bt, bm = sum(x[0] for x in b), sum(x[1] for x in b)
        d["all"] = dict(tps=tt / tm * 1000, gain=(tt / tm) / (bt / bm) - 1, pld_cycle_share=sum(x[3] for x in acc) / max(1, sum(x[2] for x in acc)), pld_token_share=sum(x[4] for x in acc) / max(1, tt))
        for c in range(nc):
            if acc[c][1] > 0 and b[c][1] > 0:
                d[CL[c]] = dict(tokens=acc[c][0], tps=acc[c][0] / acc[c][1] * 1000, gain=(acc[c][0] / acc[c][1]) / (b[c][0] / b[c][1]) - 1)
        pr[pn] = d
    out["rules"] = pr
    out["base_tps"] = sum(x[0] for x in b) / max(1e-9, sum(x[1] for x in b)) * 1000
    return out


if __name__ == "__main__":
    main()
