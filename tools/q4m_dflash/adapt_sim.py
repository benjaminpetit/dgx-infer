#!/usr/bin/env python3
"""A1 simulators of docs/qwen4_adaptive_plan.md (stage A1), CPU only (numpy). Replaces the scratch scripts of stage A0 (tools/q4m_dflash/adapt/, kept as the record of A0).

  level1   round-level replay of the S1 vLLM dumps (the A0 table); needs the npz files of adapt/extract.py
  greedy   Level 2: exact greedy trajectory replay from the A1 greedy npz (a1_gates.py greedy): drafter blocks at kq 3 / 5 / 7 at every committed position
           of the real greedy sequence, so a width policy is a real trajectory Q -> Q + 1 + min(L(Q, kq), n). Paired kq effect, tau grids, CIs.
  sampled  Level 3: first-order simulator from the sampled dumps (a1_gates.py sampled): E[tokens | drafts, n] = 1 + sum_{i <= n} prod_{j <= i} pacc_j with the
           dumped pacc_j = min(1, p/q); rules n(.) use C1 features only (prefix product of max q of the rows; plan section 4.3).
  selftest synthetic data through both paths (checks the code, makes no claim)

usage: adapt_sim.py greedy --dir DIR [--out FILE.json]   |   adapt_sim.py sampled --dir DIR [--out FILE.json]"""
import argparse
import glob
import json
import os
import sys

import numpy as np

TAUS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
BASE, RP, KQC = 28.71, 0.58, 0.24  # plan section 2: C(T, kq) = 28.71 + r (T - 4) + 0.24 (kq - 3) + A, A = 0.07 (full accept) / 0.07 + 0.58 (partial accept)
SAMP_ADD = 0.8  # sampled adds about +0.8 ms per cycle (sampler after K2, q memset) and +0.02 ms per row
STRATA6 = ["strata128", "bench128", "chat1", "code2", "strata8k", "l8k"]
PSET = ["p0", "p1", "p2", "p3", "p4"]
CLASSES = {"Strata6": STRATA6, "p0-p4": PSET, "agent": ["agent"], "long (l8k, l14k, strata8k)": ["l8k", "l14k", "strata8k"], "code (code2, l8k)": ["code2", "l8k"],
           "thinking (strata128, strata8k, agent)": ["strata128", "strata8k", "agent"], "chat/prose (chat1, bench128)": ["chat1", "bench128"]}
BLOCK = 32  # bootstrap block: consecutive positions / cycles


def cost(T, kq, full, r=2.0, sampled=False):
    c = BASE + r * (min(T, 4) - 4) + (r - 0.1) * max(T - 4, 0) + KQC * (kq - 3) + 0.07 + (0.0 if full else RP)
    if sampled:
        c += SAMP_ADD + 0.02 * (T - 4)
    return c


def softmax_max(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return 1.0 / e.sum(-1)  # max softmax = exp(0) / sum


def n_thr(cum, tau, kmax):
    """n = max{s <= kmax : P_s >= tau} (the prefix product is non increasing, so the first failure ends it), n >= 1"""
    ok = cum[..., :kmax] >= tau
    n = np.where(ok.all(-1), kmax, ok.argmin(-1))
    return np.maximum(n, 1)


def ratio_ci(num, den, blocks, nboot=2000, seed=0):
    """ratio sum(num) / sum(den) with a block bootstrap CI; num / den are per-item arrays, blocks the block id per item"""
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    sn = np.array([num[blocks == b].sum() for b in ub])
    sd = np.array([den[blocks == b].sum() for b in ub])
    pt = sn.sum() / sd.sum()
    idx = rng.integers(0, len(ub), (nboot, len(ub)))
    bs = sn[idx].sum(1) / sd[idx].sum(1)
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def gain_ci(pol, base, nboot=2000, seed=0):
    """paired gain (rate_pol / rate_base - 1) in %, items = (block id, tokens, ms) per cycle; the blocks are shared by both policies (paired)"""
    rng = np.random.default_rng(seed)
    ub = np.unique(np.concatenate([pol[0], base[0]]))
    def agg(items):
        blk, tok, ms = items
        st = np.zeros(len(ub))
        sm = np.zeros(len(ub))
        pos = np.searchsorted(ub, blk)
        np.add.at(st, pos, tok)
        np.add.at(sm, pos, ms)
        return st, sm
    pt_, pm_ = agg(pol)
    bt_, bm_ = agg(base)
    pt = (pt_.sum() / pm_.sum()) / (bt_.sum() / bm_.sum()) - 1
    idx = rng.integers(0, len(ub), (nboot, len(ub)))
    bs = (pt_[idx].sum(1) / pm_[idx].sum(1)) / (bt_[idx].sum(1) / bm_[idx].sum(1)) - 1
    return 100 * pt, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


# ------------------------------------------------------------------------------------------------------------------------------------ Level 2 (greedy)
def load_greedy(d):
    """-> {prompt: dict(Lp, out, Qs, per kq: draft, scores, cand_val, L [n_states], cum [n_states, kq], U [n_states, kq], eng summary)}"""
    P = {}
    summ = {}
    sp = os.path.join(d, "greedy_summary.jsonl")
    if os.path.exists(sp):
        for ln in open(sp):
            r = json.loads(ln)
            summ[r["prompt"]] = r
    for f in sorted(glob.glob(os.path.join(d, "greedy_*.npz"))):
        nm = os.path.basename(f)[len("greedy_"):-4]
        z = np.load(f)
        Lp = int(z["Lp"][0])
        out = z["out"]
        Qs = z["Qs"]
        rec = dict(Lp=Lp, out=out, Qs=Qs, summ=summ.get(nm), z=z)
        for kq in (3, 5, 7):
            dr = z[f"draft_kq{kq}"]
            sc = z[f"scores_kq{kq}"]
            truth = np.stack([out[Q - Lp + 1:Q - Lp + 1 + kq] for Q in Qs])
            match = (dr == truth)
            L = np.where(match.all(1), kq, match.argmin(1))
            P_ = softmax_max(sc)  # [ns, kq]
            rec[kq] = dict(draft=dr, L=L, cum=np.cumprod(P_, 1), P=P_, U=np.cumprod(softmax_max(z[f"cand_val_kq{kq}"]), 1), sc=sc)
        P[nm] = rec
    return P


def trajectory(rec, kq, nfun, r=2.0):
    """real greedy trajectory over the replay states: -> (start index of each cycle, L, n, tokens, ms)"""
    ns = len(rec["Qs"])
    d = rec[kq]
    i = 0
    st, Ls, ns_, tk, ms = [], [], [], [], []
    while i < ns:
        n = int(nfun(d, i))
        L = int(d["L"][i])
        t = 1 + min(L, n)
        st.append(i)
        Ls.append(L)
        ns_.append(n)
        tk.append(t)
        ms.append(cost(n + 1, kq, L >= n, r))
        i += t
    return np.array(st), np.array(Ls), np.array(ns_), np.array(tk, float), np.array(ms)


def pol_thr(tau, kmax):
    return lambda d, i: n_thr(d["cum"][i], tau, kmax)


def pol_fixed(n):
    return lambda d, i: n


def run_policy(P, names, kq, nfun, r=2.0):
    """concatenated per-cycle items over the prompts: (block id, tokens, ms, n, prompt idx)"""
    blk, tok, ms, nn, pi = [], [], [], [], []
    for j, nm in enumerate(names):
        st, L, n, tk, m = trajectory(P[nm], kq, nfun, r)
        blk += list(j * 100000 + st // BLOCK)
        tok += list(tk)
        ms += list(m)
        nn += list(n)
        pi += [j] * len(st)
    return np.array(blk), np.array(tok), np.array(ms), np.array(nn), np.array(pi)


def pm(x):
    return f"{x[0]:+.1f}% [{x[1]:+.1f}, {x[2]:+.1f}]"


def do_greedy(a):
    P = load_greedy(a.dir)
    res = dict(prompts=sorted(P))
    print("prompts:", sorted(P))
    # ---- validation gate: replay of fixed k = 3 (kq 3) against the engine's measured k = 3 (spec_stats), per-position and tokens / round
    print("\n== validation: Level-2 replay of fixed k = 3 (kq 3) vs the engine's measured k = 3 (same prompts, greedy)")
    val = {}
    tot_c = 0
    sim_acc = np.zeros(3)
    eng_acc = np.zeros(3)
    sim_tok = eng_tok = 0.0
    for nm, rec in sorted(P.items()):
        st, L, n, tk, ms = trajectory(rec, 3, pol_fixed(3))
        sa = np.array([(L >= i).mean() for i in (1, 2, 3)])
        e = rec["summ"]["eng_k3"] if rec["summ"] else None
        row = dict(cycles_sim=len(st), sim_acc=sa.tolist(), sim_tok=float(tk.mean()))
        if e:
            row.update(eng_cycles=e["cycles"], eng_acc=e["acc"][:3], eng_tok=e["tok_per_round"])
            sim_acc += sa * len(st)
            eng_acc += np.array(e["acc"][:3]) * len(st)
            sim_tok += tk.sum()
            eng_tok += e["tok_per_round"] * len(st)
            tot_c += len(st)
        val[nm] = row
        print(f"  {nm:10s} sim acc {np.round(sa, 3)} tok {tk.mean():.3f} | engine acc {np.round(e['acc'][:3], 3) if e else None} tok {e['tok_per_round'] if e else None}")
    if tot_c:
        d_pp = 100 * (sim_acc - eng_acc) / tot_c
        d_tok = (sim_tok - eng_tok) / tot_c
        print(f"  POOLED (cycle weighted): sim - engine = {np.round(d_pp, 2)} pp per position, {d_tok:+.3f} tok/round  -> gate (2 pp, 0.05 tok): "
              f"{'PASS' if (np.abs(d_pp) <= 2).all() and abs(d_tok) <= 0.05 else 'FAIL'}")
        res["validation"] = dict(per_prompt=val, pooled_diff_pp=d_pp.tolist(), pooled_diff_tok=d_tok,
                                 gate_pass=bool((np.abs(d_pp) <= 2).all() and abs(d_tok) <= 0.05))
    eq = [(nm, rec["summ"]["engine_vs_replay_block_equal"], rec["summ"]["n_cmp"]) for nm, rec in sorted(P.items()) if rec["summ"]]
    if eq:
        w = sum(e[2] for e in eq)
        print(f"  engine kq=7 block == replay kq=7 block at the same state: {sum(e[1] * e[2] for e in eq) / max(w, 1):.4f} over {w} cycles (bitwise equality of the 7 drafts)")
        res["block_equal"] = sum(e[1] * e[2] for e in eq) / max(w, 1)

    # ---- paired kq effect at the same states Q (positions 1-3): P(L >= i) for kq 3 / 5 / 7
    print("\n== paired kq effect: P(L >= i) at the SAME committed positions, i = 1..3 (and P(L >= i) for i = 4..7 at kq 7), all states pooled")
    allp = sorted(P)
    kqeff = {}
    for grp, names in [("all", allp)] + [(g, [n for n in ns if n in P]) for g, ns in CLASSES.items()]:
        if not names:
            continue
        rows = {}
        for kq in (3, 5, 7):
            rows[kq] = np.concatenate([P[n][kq]["L"] for n in names])
        blk = np.concatenate([np.full(len(P[n][3]["L"]), j * 100000) + np.arange(len(P[n][3]["L"])) // BLOCK for j, n in enumerate(names)])
        out = {}
        for kq in (5, 7):
            for i in (1, 2, 3):
                x3 = (rows[3] >= i).astype(float)
                xk = (rows[kq] >= i).astype(float)
                m, lo, hi = diff_ci(xk - x3, blk)
                out[f"kq{kq}-kq3 P(L>={i})"] = (100 * m, 100 * lo, 100 * hi)
            t3 = 1 + np.minimum(rows[3], 3)
            tk = 1 + np.minimum(rows[kq], 3)
            m, lo, hi = diff_ci(tk - t3, blk)
            out[f"kq{kq}-kq3 tokens at n=3"] = (m, lo, hi)
        base = [(rows[3] >= i).mean() for i in (1, 2, 3)]
        print(f"  [{grp}] states {len(rows[3])}  P(L>=i) kq3 {np.round(base, 3)}  kq7 {np.round([(rows[7] >= i).mean() for i in range(1, 8)], 3)}")
        for k_, v in out.items():
            unit = "tok" if "tokens" in k_ else "pp"
            print(f"      {k_:28s} {v[0]:+.3f} {unit} [{v[1]:+.3f}, {v[2]:+.3f}]")
        kqeff[grp] = {k_: list(map(float, v)) for k_, v in out.items()}
    res["kq_effect"] = kqeff

    # ---- policies, per class
    print("\n== policies: real greedy trajectories, gain over fixed k = 3 (kq 3) of the same prompts, paired block bootstrap 95% CI (blocks of", BLOCK, "positions)")
    res["policies"] = {}
    for grp, names in [("ALL", allp)] + [(g, [n for n in ns if n in P]) for g, ns in CLASSES.items()]:
        if not names:
            continue
        b = run_policy(P, names, 3, pol_fixed(3))
        base = (b[0], b[1], b[2])
        base_rate = b[1].sum() / b[2].sum() * 1000
        print(f"-- {grp} ({len(names)} prompts: {','.join(names)}); fixed k=3: {base_rate:.1f} tok/s (model), {b[1].mean():.3f} tok/cycle")
        gres = {}
        for label, kq, kmax in [("P0 drop-only kq3", 3, 3), ("P1 kq5 nmax5", 5, 5), ("P1 kq7 nmax7", 7, 7)]:
            best = None
            for tau in TAUS:
                p = run_policy(P, names, kq, pol_thr(tau, kmax))
                g = gain_ci((p[0], p[1], p[2]), base)
                gres[f"{label} tau={tau}"] = dict(gain=g[0], lo=g[1], hi=g[2], rows=float(p[3].mean() + 1), tok=float(p[1].mean()), ms=float(p[2].mean()))
                if best is None or g[0] > best[1][0]:
                    best = (tau, g, p)
            print(f"   {label:18s} best tau {best[0]:.2f}: {pm(best[1])}  rows {best[2][3].mean() + 1:.2f}  tok {best[2][1].mean():.3f}   | at tau 0.3: "
                  f"{pm((gres[f'{label} tau=0.3']['gain'], gres[f'{label} tau=0.3']['lo'], gres[f'{label} tau=0.3']['hi']))}")
        for kq, nn_ in [(7, 3), (7, 4), (7, 5), (5, 4)]:
            p = run_policy(P, names, kq, pol_fixed(nn_))
            g = gain_ci((p[0], p[1], p[2]), base)
            gres[f"fixed kq{kq} n={nn_}"] = dict(gain=g[0], lo=g[1], hi=g[2])
        print("   fixed (kq, n): " + "  ".join(f"({kq},{nn_}) {gres[f'fixed kq{kq} n={nn_}']['gain']:+.1f}%" for kq, nn_ in [(7, 3), (7, 4), (7, 5), (5, 4)]))
        res["policies"][grp] = gres

    res["extra"] = greedy_extra(P, allp)
    res["estimators"] = greedy_estimator_check(P, allp)
    print("\n== first-order estimators of Level 3 checked on greedy (true trajectory gain known), tau 0.3, all prompts, states = the kq 7 engine trajectory")
    for lab, g in res["estimators"].items():
        print(f"   {lab}: cycle-weighted {g['cyc']:+.1f}%   position-weighted {g['pos']:+.1f}%   true trajectory {g['truth']:+.1f}%   (truth at fraction f = {g['f']:.2f} between pos and cyc)")

    # ---- tau transfer: tune on Strata6, test on p0-p4 and reverse (kmax 7)
    print("\n== tau tuned on one set, applied to the other (kq 7, nmax 7)")
    tr = {}
    for tr_g, te_g in [("Strata6", "p0-p4"), ("p0-p4", "Strata6")]:
        trn = [n for n in CLASSES[tr_g] if n in P]
        ten = [n for n in CLASSES[te_g] if n in P]
        if not trn or not ten:
            continue
        b = run_policy(P, trn, 3, pol_fixed(3))
        best = max(TAUS, key=lambda t: gain_ci(run_policy(P, trn, 7, pol_thr(t, 7))[:3], (b[0], b[1], b[2]), nboot=10)[0])
        bt = run_policy(P, ten, 3, pol_fixed(3))
        g = gain_ci(run_policy(P, ten, 7, pol_thr(best, 7))[:3], (bt[0], bt[1], bt[2]))
        print(f"  tuned on {tr_g}: tau {best} -> {te_g}: {pm(g)}")
        tr[f"{tr_g}->{te_g}"] = dict(tau=best, gain=g[0], lo=g[1], hi=g[2])
    res["tau_transfer"] = tr

    # ---- calibration of the prefix product (kq 7 states, all prompts) and a second feature
    print("\n== calibration at kq 7: P(L >= i | prefix product of max softmax in bin), positions 1..7 pooled; leave-one-prompt-out Brier of pi-hat (f2 alone vs f2 + f4 logistic)")
    cum = np.concatenate([P[n][7]["cum"] for n in allp])
    Ucum = np.concatenate([P[n][7]["U"] for n in allp])
    L7 = np.concatenate([P[n][7]["L"] for n in allp])
    edges = [0, .1, .2, .3, .4, .5, .7, .9, 1.01]
    x = cum.ravel()
    y = (L7[:, None] >= np.arange(1, 8)[None]).ravel()
    bidx = np.digitize(x, edges) - 1
    cal = [(edges[j], float(y[bidx == j].mean()), int((bidx == j).sum())) for j in range(len(edges) - 1) if (bidx == j).sum()]
    print("  " + " ".join(f"[{e:.1f}+: {p:.2f} n{c}]" for e, p, c in cal))
    res["calibration"] = cal
    res["feature_models"] = feature_models(P, allp)
    return res



def pihat_models(P, names, feats):
    """leave-one-prompt-out calibrated pi-hat_i = P(L >= i | features) at kq 7 per state, monotone in i (cummin): dict name -> [ns, 7]"""
    rows = []
    for j, n in enumerate(names):
        d = P[n][7]
        for i in range(7):
            sc = np.sort(d["sc"][:, i, :], -1)
            marg = sc[:, -1] - sc[:, -2]
            rows.append((j, i, d["cum"][:, i], d["U"][:, i], marg, (d["L"] >= i + 1).astype(float)))
    eps = 1e-4

    def X_of(f2, f4, marg, pos):
        cols = [np.ones(len(f2)), np.log(np.clip(f2, eps, 1))]
        if feats == "f2+f4":
            cols += [np.log(np.clip(f4, eps, 1)), np.log1p(marg), pos]
        return np.stack(cols, 1)
    Xs = [X_of(f2, f4, m, np.full(len(f2), i + 1.0)) for (j, i, f2, f4, m, y) in rows]
    ys = [r[5] for r in rows]
    pj = np.array([r[0] for r in rows])
    out = {}
    for j, n in enumerate(names):
        tr = [k for k in range(len(rows)) if pj[k] != j]
        w = fit_logit(np.concatenate([Xs[k] for k in tr]), np.concatenate([ys[k] for k in tr]))
        cols = [1 / (1 + np.exp(-(Xs[k] @ w))) for k in range(len(rows)) if pj[k] == j]
        out[n] = np.minimum.accumulate(np.stack(cols, 1), 1)
    return out


def greedy_extra(P, names):
    """per-prompt table, mean-of-prompts gain (Strata protocol), leave-one-prompt-out tau, kq 5 vs 7 paired, P2 with calibrated pi-hat"""
    res = {}
    print("\n== per-prompt gains over fixed k = 3 (tau 0.3 a priori; real trajectories; model tok/s)")
    print("   prompt      k3 tok/s | P0 kq3   | P1 kq5   | P1 kq7   | P1 kq7 tau0.25 | rows kq7")
    per = {}
    for nm in names:
        b = run_policy(P, [nm], 3, pol_fixed(3))
        br = b[1].sum() / b[2].sum() * 1000
        row = [br]
        for kq, km in [(3, 3), (5, 5), (7, 7)]:
            p = run_policy(P, [nm], kq, pol_thr(0.3, km))
            row.append(100 * ((p[1].sum() / p[2].sum() * 1000) / br - 1))
        p = run_policy(P, [nm], 7, pol_thr(0.25, 7))
        row.append(100 * ((p[1].sum() / p[2].sum() * 1000) / br - 1))
        row.append(float(p[3].mean() + 1))
        per[nm] = row
        print(f"   {nm:10s} {row[0]:7.1f} | {row[1]:+6.1f}% | {row[2]:+6.1f}% | {row[3]:+6.1f}% | {row[4]:+6.1f}%       | {row[5]:.2f}")
    res["per_prompt"] = per
    for lab, ix in [("P0 kq3", 1), ("P1 kq5", 2), ("P1 kq7", 3), ("P1 kq7 tau.25", 4)]:
        for grp, ns in [("all prompts", names), ("Strata6", [n for n in STRATA6 if n in per]), ("p0-p4", [n for n in PSET if n in per])]:
            if ns:
                g = np.array([per[n][ix] for n in ns])
                print(f"   mean-of-prompts gain, {lab}, {grp}: {g.mean():+.2f}% (sd over prompts {g.std(ddof=1) if len(g) > 1 else 0:.2f}, min {g.min():+.1f}, max {g.max():+.1f})")
                res[f"mean_of_prompts {lab} {grp}"] = float(g.mean())
    # leave-one-prompt-out tau (kq 7 / 5 / 3): the pooled gain with each prompt's tau picked on the others
    print("\n== leave-one-prompt-out tau: pooled gain with tau chosen on the other 12 prompts (no tuning on the tested prompt)")
    lo = {}
    for label, kq, km in [("P0 kq3", 3, 3), ("P1 kq5", 5, 5), ("P1 kq7", 7, 7)]:
        its = {t: {nm: run_policy(P, [nm], kq, pol_thr(t, km)) for nm in names} for t in TAUS}
        bs = {nm: run_policy(P, [nm], 3, pol_fixed(3)) for nm in names}
        chosen = {}
        for nm in names:
            oth = [n for n in names if n != nm]
            rate = lambda t: sum(its[t][n][1].sum() for n in oth) / sum(its[t][n][2].sum() for n in oth)  # noqa: E731
            chosen[nm] = max(TAUS, key=rate)
        # assemble the pooled items with blocks offset per prompt
        def cat(f, j_off=100000):
            blk, tok, ms = [], [], []
            for j, nm in enumerate(names):
                it = f(nm)
                blk.append(it[0] % 100000 + j * 100000 if False else it[0] + j * 100000)
                tok.append(it[1])
                ms.append(it[2])
            return np.concatenate(blk), np.concatenate(tok), np.concatenate(ms)
        pol = cat(lambda nm: its[chosen[nm]][nm])
        base = cat(lambda nm: bs[nm])
        g = gain_ci(pol, base)
        print(f"   {label}: {pm(g)}   taus chosen: {sorted(set(chosen.values()))}")
        lo[label] = dict(gain=g[0], lo=g[1], hi=g[2], taus=chosen)
    res["lopo_tau"] = lo
    # paired kq7 vs kq5 (same tau grid best tau fixed 0.3 and 0.25)
    print("\n== paired: P1 kq7 vs P1 kq5 (nmax = kq), same prompts, pooled gain of kq7 over kq5")
    b5 = run_policy(P, names, 5, pol_thr(0.3, 5))
    for t in (0.25, 0.3):
        p7 = run_policy(P, names, 7, pol_thr(t, 7))
        g = gain_ci(p7[:3], b5[:3])
        print(f"   kq7 tau {t} over kq5 tau 0.3: {pm(g)}")
        res[f"kq7 tau{t} over kq5"] = g
    # P2 rate-optimal with calibrated pi-hat (LOPO logistic), kq 7 and 5
    print("\n== P2 rate-optimal n = argmax (1 + sum pi-hat) / C(n+1, kq) with leave-one-prompt-out calibrated pi-hat (kq 7 states; pi-hat from kq 7 features, prefix-shared with kq 5 / 3)")
    b3 = run_policy(P, names, 3, pol_fixed(3))
    for feats in ("f2", "f2+f4"):
        ph = pihat_models(P, names, feats)
        for kq in (3, 5, 7):
            def mk_n(kq=kq):
                def f(d, i, nm=None):
                    return None
                return f
            blk, tok, ms = [], [], []
            for j, nm in enumerate(names):
                pi = ph[nm]
                costs = np.array([cost(n + 1, kq, True) + 0.5 * RP for n in range(1, kq + 1)])
                nfn = lambda d, i, pi=pi: int(np.argmax((1 + np.cumsum(pi[i, :kq])) / costs)) + 1  # noqa: E731
                st, L, n, tk, m = trajectory(P[nm], kq, nfn)
                blk += list(j * 100000 + st // BLOCK)
                tok += list(tk)
                ms += list(m)
            g = gain_ci((np.array(blk), np.array(tok), np.array(ms)), (b3[0], b3[1], b3[2]))
            print(f"   P2 {feats:6s} kq {kq}: {pm(g)}")
            res[f"P2 {feats} kq{kq}"] = g
    return res


def greedy_estimator_check(P, names, tau=0.3):
    """The first-order estimators used by Level 3 (sampled, no trajectory) evaluated on the GREEDY data, where the true trajectory gain is known.
    states = the real kq 7 engine trajectory's cycle states (what a dump gives); cyc = sum tokens / sum ms over those cycles (cycle weighted),
    pos = local renewal estimate weighting each state by the positions its cycle covered (rate = sum w / sum w ms / t).
    -> {policy: dict(cyc, pos, truth, f)} gains in %, f = (truth - pos) / (cyc - pos): where the truth sits between the two estimators"""
    def states(nm):
        z = P[nm]["z"]
        Qs = list(P[nm]["Qs"])
        idx, w = [], []
        for i in range(1, len(z["eng_c"]) - 1):
            Q = int(z["eng_pos0"][i] + z["eng_c"][i])
            if Q in Qs:
                idx.append(Qs.index(Q))
                w.append(z["eng_c"][i + 1])
        return np.array(idx), np.array(w, float)

    def est(kq, nf):
        T = M = WM = W = 0.0
        for nm in names:
            d = P[nm][kq]
            idx, w = states(nm)
            n = np.array([nf(d, i) for i in idx])
            L = d["L"][idx]
            t = 1 + np.minimum(L, n)
            ms = np.array([cost(int(a) + 1, kq, l >= a) for a, l in zip(n, L)])
            T += t.sum()
            M += ms.sum()
            W += w.sum()
            WM += (w * ms / t).sum()
        return T / M * 1000, W / WM * 1000
    bc, bp = est(3, pol_fixed(3))
    bt = run_policy(P, names, 3, pol_fixed(3))
    btr = bt[1].sum() / bt[2].sum()
    out = {}
    for lab, kq, km in [("P0 kq3", 3, 3), ("P1 kq5", 5, 5), ("P1 kq7", 7, 7)]:
        c, ps = est(kq, pol_thr(tau, km))
        pt = run_policy(P, names, kq, pol_thr(tau, km))
        tr = (pt[1].sum() / pt[2].sum()) / btr
        g = dict(cyc=100 * (c / bc - 1), pos=100 * (ps / bp - 1), truth=100 * (tr - 1))
        g["f"] = (g["truth"] - g["pos"]) / (g["cyc"] - g["pos"]) if abs(g["cyc"] - g["pos"]) > 1e-9 else 1.0
        out[lab] = g
    return out


def diff_ci(d, blk, nboot=2000, seed=1):
    rng = np.random.default_rng(seed)
    ub = np.unique(blk)
    pos = np.searchsorted(ub, blk)
    s = np.zeros(len(ub))
    c = np.zeros(len(ub))
    np.add.at(s, pos, d)
    np.add.at(c, pos, 1.0)
    idx = rng.integers(0, len(ub), (nboot, len(ub)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fit_logit(X, y, l2=1e-3, it=30):
    w = np.zeros(X.shape[1])
    for _ in range(it):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(X.shape[1])
        w -= np.linalg.solve(H, g)
    return w


def feature_models(P, names):
    """leave-one-prompt-out: Brier / logloss of P(L >= i) from f2 alone (binned isotonic-like table) and from a logistic regression on [1, log f2, log f4-prefix, log margin1, i]"""
    rows = []
    for j, n in enumerate(names):
        d = P[n][7]
        ns = len(d["L"])
        for i in range(7):
            sc = np.sort(d["sc"][:, i, :], -1)
            marg = sc[:, -1] - sc[:, -2]
            rows.append(np.stack([np.full(ns, j), np.full(ns, i + 1), d["cum"][:, i], d["U"][:, i], marg, (d["L"] >= i + 1).astype(float)], 1))
    A = np.concatenate(rows)
    pid, pos, f2, f4, marg, y = A.T
    eps = 1e-4
    X1 = np.stack([np.ones(len(y)), np.log(np.clip(f2, eps, 1))], 1)
    X2 = np.stack([np.ones(len(y)), np.log(np.clip(f2, eps, 1)), np.log(np.clip(f4, eps, 1)), np.log1p(marg), pos], 1)
    out = {}
    for lab, X in [("f2 logistic", X1), ("f2+f4+margin+pos logistic", X2)]:
        pr = np.zeros(len(y))
        for j in range(len(names)):
            te = pid == j
            w = fit_logit(X[~te], y[~te])
            pr[te] = 1 / (1 + np.exp(-(X[te] @ w)))
        pc = np.clip(pr, 1e-6, 1 - 1e-6)
        out[lab] = dict(brier=float(((pr - y) ** 2).mean()), logloss=float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()))
        print(f"  {lab:28s} Brier {out[lab]['brier']:.4f}  logloss {out[lab]['logloss']:.4f}")
    pr = np.clip(f2, 0, 1)
    out["raw f2 (uncalibrated)"] = dict(brier=float(((pr - y) ** 2).mean()))
    print(f"  raw f2 as probability        Brier {out['raw f2 (uncalibrated)']['brier']:.4f}")
    return out


# ------------------------------------------------------------------------------------------------------------------------------------ Level 3 (sampled)
def load_sampled(d, k):
    """-> {prompt: list of per-stream dicts of cycles: feat (round i - 1) and pacc / c (round i)}"""
    P = {}
    for f in sorted(glob.glob(os.path.join(d, f"sampled_k{k}_*.npz"))):
        nm = os.path.basename(f)[len(f"sampled_k{k}_"):-4]
        z = np.load(f)
        seeds = sorted({int(key.split("_")[0][1:]) for key in z.files if key.startswith("s") and key.endswith("_qmax")})
        streams = []
        for sd in seeds:
            g = lambda key: z[f"s{sd}_{key}"]  # noqa: E731
            qmax, qd, pacc, c, T = g("qmax"), g("qd"), g("pacc"), g("c"), g("T")
            n = len(c)
            kq = qmax.shape[1]
            cyc = dict(qmax=qmax[:n - 1], qd=qd[:n - 1], pacc=pacc[1:n, :kq], c=c[1:n], T=T[1:n], draft=g("draft")[:n - 1],
                       scores=g("scores")[:n - 1], pos0=g("pos0")[1:n], emit=g("emit")[1:n], pos_start=g("pos0")[:n - 1])
            cyc["Pmax"] = softmax_max(cyc["scores"])  # max softmax at temperature 1 of the realised scores (greedy-style feature, for comparison)
            streams.append(cyc)
        P[nm] = streams
    return P


def exp_tokens(pacc, n):
    """E[tokens | drafts, width n] per cycle: 1 + sum_{i <= n} prod_{j <= i} pacc_j  (n per cycle, array)"""
    cp = np.cumprod(pacc, 1)
    idx = np.arange(pacc.shape[1])[None]
    return 1 + (cp * (idx < n[:, None])).sum(1), np.where(n > 0, cp[np.arange(len(n)), np.maximum(n - 1, 0)], 1.0)


def sim_rule(cy, kq, nfun, r=2.0, ckq=None):
    """expected tokens and ms per cycle under a C1 rule: n from (qmax prefix product); cost with P(all n accepted) for the replay share"""
    n = nfun(cy)
    et, pfull = exp_tokens(cy["pacc"][:, :kq], n)
    ms = np.array([cost(int(x) + 1, ckq or kq, True, r, True) for x in n]) + (1 - pfull) * RP  # ckq: query width the cost is charged at (fixed k = 3 baseline: 3)
    return et, ms, n


def do_sampled(a):
    P7 = load_sampled(a.dir, 7)
    P3 = load_sampled(a.dir, 3)
    names = sorted(P7)
    print("prompts:", names)
    res = dict(prompts=names)
    qs = np.concatenate([np.concatenate([s["qmax"] for s in P7[n]]) for n in names])
    print(f"cycles at k=7: {sum(len(s['c']) for n in names for s in P7[n])}; qsum check done at dump time (see summary jsonl)")

    def items(P, kq, nfun, names_, r=2.0, ckq=None):
        blk, tok, ms, nn = [], [], [], []
        for j, nm in enumerate(names_):
            for si, s in enumerate(P[nm]):
                et, m, n = sim_rule(s, kq, nfun, r, ckq)
                base_id = j * 100000 + si * 1000
                blk += list(base_id + np.arange(len(et)) // BLOCK)
                tok += list(et)
                ms += list(m)
                nn += list(n)
        return np.array(blk), np.array(tok), np.array(ms), np.array(nn)

    def thr(tau, kmax, feat="qmax"):
        def f(cy):
            cum = np.cumprod(cy[feat] if feat == "qmax" else cy[feat], 1)
            return n_thr(cum[:, :kmax], tau, kmax)
        return f

    fixed = lambda n_: (lambda cy: np.full(len(cy["c"]), n_))  # noqa: E731

    # ---- validation: simulated fixed k = 3 from the k = 7 dump vs the actual k = 3 dump (same prompts, same seeds)
    print("\n== validation: per-position acceptance, fixed k = 3: E from the k=7 dump (first 3 pacc) vs realised in the k=3 dump (cycle weighted, per class)")
    val = {}
    for grp, ns in [("ALL", names)] + [(g, [n for n in v if n in P7 and n in P3]) for g, v in CLASSES.items()]:
        ns = [n for n in ns if n in P7 and n in P3]
        if not ns:
            continue
        c7 = {k: np.concatenate([np.concatenate([np.cumprod(s["pacc"][:, :3], 1)[:, i] for s in P7[n]]) for n in ns]).mean() for i, k in enumerate((1, 2, 3))}
        c3e = {k: np.concatenate([np.concatenate([np.cumprod(s["pacc"][:, :3], 1)[:, i] for s in P3[n]]) for n in ns]).mean() for i, k in enumerate((1, 2, 3))}
        c3r = [np.concatenate([np.concatenate([(s["c"] - 1 >= i).astype(float) for s in P3[n]]) for n in ns]).mean() for i in (1, 2, 3)]
        t7 = np.concatenate([np.concatenate([1 + np.cumprod(s["pacc"][:, :3], 1).sum(1) for s in P7[n]]) for n in ns]).mean()
        t3 = np.concatenate([np.concatenate([s["c"].astype(float) for s in P3[n]]) for n in ns]).mean()
        print(f"  [{grp}] k7-sim P(acc>=i) {np.round(list(c7.values()), 3)} tok {t7:.3f} | k3 realised {np.round(c3r, 3)} tok {t3:.3f} | k3 E[.|drafts] {np.round(list(c3e.values()), 3)}")
        val[grp] = dict(sim_k7=list(map(float, c7.values())), real_k3=list(map(float, c3r)), eE_k3=list(map(float, c3e.values())), tok_sim=float(t7), tok_real=float(t3))
    res["validation"] = val

    res["policies"] = {}
    print("\n== policies (first order, E[tokens | drafts, n]): gain over fixed k = 3.  Baselines: A = fixed k=3 simulated from the k=7 dump (same drafts truncated),"
          " B = the actual k=3 dump (E[tokens | its drafts])")
    for grp, ns in [("ALL", names)] + [(g, [n for n in v if n in P7]) for g, v in CLASSES.items()]:
        ns = [n for n in ns if n in P7]
        if not ns:
            continue
        bA = items(P7, 7, fixed(3), ns, ckq=3)
        bB = items(P3, 3, fixed(3), [n for n in ns if n in P3]) if all(n in P3 for n in ns) else None
        print(f"-- {grp} ({len(ns)} prompts): fixed k=3 A: {bA[1].sum() / bA[2].sum() * 1000:.1f} tok/s (model) {bA[1].mean():.3f} tok/cyc"
              + (f"; B: {bB[1].sum() / bB[2].sum() * 1000:.1f} {bB[1].mean():.3f}" if bB else ""))
        gres = {}
        for label, kq, kmax in [("P0 drop-only kq3 (k3 dump)", 3, 3), ("P0 drop-only (k7 dump, n<=3, kq3 cost)", 7, 3), ("P1 kq5 nmax5 (k7 dump)", 5, 5), ("P1 kq7 nmax7", 7, 7)]:
            best = None
            for tau in TAUS:
                if label.startswith("P0 drop-only kq3"):
                    if bB is None:
                        break
                    p = items(P3, 3, thr(tau, 3), [n for n in ns if n in P3])
                    g = gain_ci((p[0], p[1], p[2]), (bB[0], bB[1], bB[2]))
                else:
                    p = items(P7, kq, thr(tau, kmax), ns, ckq=3 if label.startswith("P0") else None)
                    g = gain_ci((p[0], p[1], p[2]), (bA[0], bA[1], bA[2]))
                gres[f"{label} tau={tau}"] = dict(gain=g[0], lo=g[1], hi=g[2], rows=float(p[3].mean() + 1), tok=float(p[1].mean()))
                if best is None or g[0] > best[1][0]:
                    best = (tau, g, p)
            if best:
                k3 = gres.get(f"{label} tau=0.3")
                print(f"   {label:40s} best tau {best[0]:.2f}: {pm(best[1])} rows {best[2][3].mean() + 1:.2f} tok {best[2][1].mean():.3f}"
                      + (f" | tau 0.3: {pm((k3['gain'], k3['lo'], k3['hi']))}" if k3 else ""))
        # oracle bound: best fixed n per prompt (k7 dump) and per-cycle oracle n (non-causal upper bound, not exact)
        orc = items(P7, 7, lambda cy: exp_tokens_argmax(cy), ns)
        g = gain_ci((orc[0], orc[1], orc[2]), (bA[0], bA[1], bA[2]))
        gres["oracle per-cycle n (non-causal bound)"] = dict(gain=g[0], lo=g[1], hi=g[2])
        print(f"   oracle per-cycle n (NOT implementable, bound): {pm(g)}")
        res["policies"][grp] = gres

    # ---- bias-calibrated central estimate. The cycle-weighted first-order estimate above over-states gains of the long blocks (the greedy check shows by how much, because
    # there the true trajectory is known); the position-weighted one under-states them. f from the greedy data places the truth between the two.
    fcal = {}
    if a.greedy_dir:
        Pg = load_greedy(a.greedy_dir)
        est = greedy_estimator_check(Pg, sorted(Pg))
        fcal = {k_: v["f"] for k_, v in est.items()}
        print("\n== calibration of the first-order estimators on greedy (f = where the true trajectory gain lies between position-weighted (f=0) and cycle-weighted (f=1)):", {k_: round(v, 2) for k_, v in fcal.items()})
        res["greedy_f"] = fcal

        def two(P_, kq, nf, ns_, base_P, base_kq, base_nf, r=2.0):
            def collect(PP, kq_, nf_, nn_, ckq_=None):
                blk, tk, ms, w = [], [], [], []
                for j, nm in enumerate(nn_):
                    for si, s_ in enumerate(PP[nm]):
                        et, m, _n = sim_rule(s_, kq_, nf_, r, ckq_)
                        blk += list(j * 100000 + si * 1000 + np.arange(len(et)) // BLOCK)
                        tk += list(et)
                        ms += list(m)
                        w += list(s_["c"].astype(float))
                return [np.array(x) for x in (blk, tk, ms, w)]
            p_ = collect(P_, kq, nf, ns_)
            b_ = collect(base_P, base_kq, base_nf, ns_, 3)
            return p_, b_

        def cal_gain(p_, b_, f, nboot=1500, seed=3):
            rng = np.random.default_rng(seed)
            ub = np.unique(np.concatenate([p_[0], b_[0]]))

            def agg(it):
                blk, tk, ms, w = it
                pos = np.searchsorted(ub, blk)
                out = []
                for v in (tk, ms, w, w * ms / tk):
                    z_ = np.zeros(len(ub))
                    np.add.at(z_, pos, v)
                    out.append(z_)
                return out
            Pa, Ba = agg(p_), agg(b_)

            def g3(idx):
                def rt(A_):
                    t_, m_, w_, wm_ = [x[idx].sum() for x in A_]
                    return t_ / m_, w_ / wm_
                pc, pp_ = rt(Pa)
                bc_, bp_ = rt(Ba)
                gc, gp = pc / bc_ - 1, pp_ / bp_ - 1
                return 100 * gc, 100 * gp, 100 * (gp + f * (gc - gp))
            pt = g3(np.arange(len(ub)))
            bs = np.array([g3(rng.integers(0, len(ub), len(ub))) for _ in range(nboot)])
            return pt, np.percentile(bs[:, 2], 2.5), np.percentile(bs[:, 2], 97.5)
        print("\n== calibrated central sampled estimates (gain over fixed k = 3 on the same states): [cycle-weighted raw | position-weighted | calibrated central with 95% CI of the calibrated value]")
        res["calibrated"] = {}
        for grp, ns in [("ALL", names)] + [(g_, [n for n in v if n in P7]) for g_, v in CLASSES.items()]:
            ns = [n for n in ns if n in P7]
            if not ns:
                continue
            row = {}
            for lab, PP, kq, km, fk, bP, bkq in [("P0 kq3", P3, 3, 3, "P0 kq3", P3, 3), ("P1 kq5", P7, 5, 5, "P1 kq5", P7, 7), ("P1 kq7", P7, 7, 7, "P1 kq7", P7, 7)]:
                if lab.startswith("P0") and not all(n in P3 for n in ns):
                    continue
                for tau in (0.25, 0.3, 0.35):
                    p_, b_ = two(PP, kq, thr(tau, km), ns, bP, bkq, fixed(3))
                    (gc, gp, gcal), lo_, hi_ = cal_gain(p_, b_, fcal[fk])
                    row[f"{lab} tau={tau}"] = dict(cyc=gc, pos=gp, cal=gcal, lo=lo_, hi=hi_)
                    if tau == 0.3:
                        print(f"   {grp:38s} {lab:7s} tau 0.3: raw {gc:+5.1f}% | pos {gp:+5.1f}% | calibrated {gcal:+5.1f}% [{lo_:+.1f}, {hi_:+.1f}]")
            res["calibrated"][grp] = row

    # ---- feature comparison: the C1 feature (max q) against the score-only feature, same rule
    print("\n== feature comparison on the k=7 dump (tau 0.3, nmax 7): prefix product of max q (C1) vs of max softmax of the walk scores (f2 greedy-style; a function of the scores, C1 as well)")
    cmpf = {}
    bA = items(P7, 7, fixed(3), names, ckq=3)
    for lab, feat in [("max q (C1)", "qmax"), ("max softmax of scores at T=1", "Pmax")]:
        for tau in (0.2, 0.3, 0.4):
            p = items(P7, 7, thr(tau, 7, feat), names)
            g = gain_ci((p[0], p[1], p[2]), (bA[0], bA[1], bA[2]))
            print(f"   {lab:30s} tau {tau}: {pm(g)}")
            cmpf[f"{lab} tau={tau}"] = g[0]
    res["feature_compare"] = cmpf
    # reached-row calibration: P(accepted >= i | cum qmax bin) from realised c, k=7 dump
    cum = np.concatenate([np.concatenate([np.cumprod(s["qmax"], 1) for s in P7[n]]) for n in names])
    acc = np.concatenate([np.concatenate([s["c"] - 1 for s in P7[n]]) for n in names])
    edges = [0, .1, .2, .3, .4, .5, .7, .9, 1.01]
    x = cum.ravel()
    y = (acc[:, None] >= np.arange(1, 8)[None]).ravel()
    bi = np.digitize(x, edges) - 1
    print("   calibration P(acc>=i | cum qmax bin): " + " ".join(f"[{edges[j]:.1f}+: {y[bi == j].mean():.2f} n{(bi == j).sum()}]" for j in range(len(edges) - 1) if (bi == j).sum()))
    return res


def exp_tokens_argmax(cy):
    cp = np.cumprod(cy["pacc"], 1)
    # rate-oracle per cycle: n maximising E / cost (non causal)
    ks = np.arange(1, cp.shape[1] + 1)
    E = 1 + np.cumsum(cp, 1)
    c = np.array([cost(int(n) + 1, cp.shape[1], True, 2.0, True) + (1 - 0.5) * RP for n in ks])
    return (E / c[None]).argmax(1) + 1


# ------------------------------------------------------------------------------------------------------------------------------------ level 1 (A0) + selftest
def do_level1(a):
    k3 = np.load(os.path.join(a.dir, "tap_block_input_k3_feat.npz"))
    k7 = np.load(os.path.join(a.dir, "tap_block_input_k7_feat.npz"))

    def rate(acc, n, kq):
        tok = 1 + np.minimum(acc, n)
        ms = np.array([cost(int(x) + 1, kq, ac >= x) for ac, x in zip(acc, n)])
        return tok.sum() / ms.sum() * 1000
    b = rate(k3["acc"], np.full(len(k3["acc"]), 3), 3)
    print(f"fixed k=3 {b:.1f}")
    for lab, d, kq, km in [("P0", k3, 3, 3), ("P1 kq5", k7, 5, 5), ("P1 kq7", k7, 7, 7)]:
        best = max((rate(d["acc"], n_thr(d["cum"], t, km), kq), t) for t in TAUS)
        print(f"{lab}: best tau {best[1]} {best[0]:.1f} ({100 * (best[0] / b - 1):+.1f}%)")


def synth(dirn, rng):
    os.makedirs(dirn, exist_ok=True)
    for nm in ["strata128", "p0", "agent"]:
        Lp, N = 100, 300
        out = rng.integers(0, 50000, N)
        Qs = np.arange(Lp, Lp + N - 8)
        arr = dict(out=out, Lp=np.array([Lp]), Qs=Qs)
        for kq in (3, 5, 7):
            truth = np.stack([out[Q - Lp + 1:Q - Lp + 1 + 7] for Q in Qs])[:, :kq].copy()
            keep = rng.random(truth.shape) < 0.8
            keep = np.cumprod(keep, 1).astype(bool)
            truth[~keep] = -1
            arr[f"draft_kq{kq}"] = truth
            arr[f"scores_kq{kq}"] = rng.normal(size=(len(Qs), kq, 16)).astype(np.float32) * 2
            arr[f"cand_val_kq{kq}"] = rng.normal(size=(len(Qs), kq, 16)).astype(np.float32) * 2
            arr[f"idx_kq{kq}"] = np.zeros((len(Qs), kq), np.int32)
        np.savez(os.path.join(dirn, f"greedy_{nm}.npz"), **arr)
    # sampled
    for k in (3, 7):
        for nm in ["strata128", "p0", "agent"]:
            arrs = {}
            for sd in (1, 2):
                R = 60
                arrs[f"s{sd}_qmax"] = rng.uniform(0.2, 1, (R, k)).astype(np.float32)
                arrs[f"s{sd}_qd"] = arrs[f"s{sd}_qmax"] * 0.8
                arrs[f"s{sd}_pacc"] = np.pad(rng.uniform(0.3, 1, (R, k)), ((0, 0), (0, 8 - k)), constant_values=np.nan).astype(np.float32)
                arrs[f"s{sd}_c"] = rng.integers(1, k + 2, R)
                arrs[f"s{sd}_T"] = np.full(R, k + 1)
                arrs[f"s{sd}_draft"] = rng.integers(0, 100, (R, k))
                arrs[f"s{sd}_scores"] = rng.normal(size=(R, k, 16)).astype(np.float32)
                arrs[f"s{sd}_pos0"] = np.arange(R)
                arrs[f"s{sd}_emit"] = rng.integers(0, 100, (R, 8))
            np.savez(os.path.join(dirn, f"sampled_k{k}_{nm}.npz"), **arrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["level1", "greedy", "sampled", "selftest"])
    ap.add_argument("--dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--greedy-dir", default="", help="sampled: greedy replay dir, calibrates the first-order estimators")
    a = ap.parse_args()
    if a.mode == "selftest":
        import tempfile
        d = tempfile.mkdtemp()
        synth(d, np.random.default_rng(0))
        a.dir = d
        do_greedy(a)
        do_sampled(a)
        return
    res = {"level1": do_level1, "greedy": do_greedy, "sampled": do_sampled}[a.mode](a)
    if a.out and res:
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
