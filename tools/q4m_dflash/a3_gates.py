#!/usr/bin/env python3
"""A3 gates (docs/qwen4_adaptive_plan.md stage A3): adaptive DFlash verify width for SAMPLED requests (temperature > 0).

Limits and the multiple-testing rule are fixed here BEFORE the first measurement and are not changed afterwards (the S3 rules, extended):
  * Every distribution test is a chi-square p-value (goodness of fit against an exact closed form for the synthetic rows, two-sample against the non-speculative
    sampler end to end) plus the total-variation limits of S3 / M1 (TV <= 4 / sqrt(N), pair TV scaled by the noise floor).
  * Family-wise error control by Holm-Bonferroni at ALPHA = 0.01 per family: "synthA" (production rule on the synthetic seam), "e2e", "extra". A family passes
    when Holm rejects nothing (smallest p >= ALPHA / m) and every TV limit holds.
  * NEGATIVE CONTROLS (family "ctrl_<rule>"): rules that violate C1 / C2 on purpose, in the same seam against the same exact laws. A control is DETECTED when
    Holm over its own p-values (ALPHA = 0.01) rejects at least one hypothesis or a TV limit fails; the gate requires every control to be detected (the test has
    power). The first token (row 1 is always verified) is exact under every rule; the pair (t0, t1), the accepted count (production rule only: its exact DP) and the
    third token given "cycle 1 rejected row 1 and cycle 2 accepted its row 1" (the statistic that sees the second cycle's width) carry the power.
  * The exact accepted-count law under the production rule is a DP over the draft chain: n >= j iff prod_{i <= j} max q_i >= tau (j >= 2), so
    A_j = P(accepted >= j) = sum over chains of prod min(q, p) restricted to the chains with that product >= tau. Chains whose product sits within 4e-6 (relative) of
    tau are counted as ambiguous (float vs double); a case with more than 1e-5 of ambiguous mass is redrawn.

  synth   production kernels (df_walk_sample + sample_rows + spec_accept_samp + the width rule df_policy_n_conf) through _dgxi_q4m.df_sample_test, adaptive width
  neg     the negative controls
  e2e     first tokens of N sampled generations, adaptive DFlash against non-speculative samp_token, disjoint seed ranges per arm
  extra   the all-parameters prompt (penalties) the same way
  seed    same seed identical, graph == eager, adaptive engaged, temperature 0 == generate_fast
  speed   sampled engine speed: fixed k = 3 against adaptive, paired, interleaved
usage: a3_gates.py MODE[,MODE] --model /model --ckpt /ckpt --dv-order FILE [--out FILE]"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "eval", "spec"))
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_cuda"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
import samp_checks as sc  # noqa: E402
from q4m_m1_gates import Eng, bf16, gen_arm, proc, rows_of  # noqa: E402
from s3_gates import V_FULL, Walk  # noqa: E402
from a1_gates import STOP  # noqa: E402

ALPHA = 0.01
RULE_P1, RULE_QD, RULE_HYST, RULE_LATER = 1, 2, 3, 4
KEYS = ("p_first", "p_pair", "p_count", "p_y3", "pvalue")


class Rec:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, family="", **kw):
        row = dict(name=name, ok=bool(ok), family=family)
        for k, v in kw.items():
            row[k] = float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer,)) else v)
        self.rows.append(row)
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps({k: v for k, v in kw.items() if isinstance(v, (int, float)) and v is not None})[:300], flush=True)

    def holm(self, fams=None):
        out = {}
        for fam in sorted({r["family"] for r in self.rows if r["family"]}):
            if fams is not None and fam not in fams:
                continue
            ps = []
            for r in self.rows:
                if r["family"] != fam:
                    continue
                for key in KEYS:
                    if r.get(key) is not None:
                        ps.append((r[key], r["name"], key))
            ps.sort()
            m = len(ps)
            rej = []
            for i, (p, n, k) in enumerate(ps):  # Holm step-down
                if p <= ALPHA / (m - i):
                    rej.append((p, n, k))
                else:
                    break
            tv_bad = [r["name"] for r in self.rows if r["family"] == fam and not r.get("tv_ok", True)]
            out[fam] = dict(m=m, alpha=ALPHA, smallest_p=ps[0][0] if ps else None, smallest_where=ps[0][1:] if ps else None, holm_threshold_smallest=ALPHA / max(m, 1),
                            rejected=rej, tv_failures=tv_bad, passed=(not rej) and not tv_bad, n_p_below_1e3=sum(1 for p in ps if p[0] < 1e-3))
        return out


# ------------------------------------------------------------------------------------------------ the exact accepted-count law under the production rule
def count_dist_rule(W, pp, K, P, tau):
    """A_j = P(accepted >= j) for the cycle starting at row 0 with the width n = max{s : prod_{i <= s} maxq_i >= tau} (n >= 1). Returns pc [K + 1], A, flags."""
    amb = False
    cache = {}

    def tab(r, prev):
        nonlocal amb
        key = (r, prev)
        if key not in cache:
            q16, a = W.q16(r, prev, P)
            amb |= bool(a)
            cache[key] = (np.minimum(q16, pp[r][W.cand_tok[r]]), float(q16.max()))
        return cache[key]

    prev = np.array([int(W.anchors[0])])
    Pp = np.array([1.0])
    w = np.array([1.0])
    A = [1.0]
    amb_w = 0.0
    pruned = 0.0
    for r in range(K):
        up = np.unique(prev)
        tabs = [tab(r, int(u)) for u in up]
        Mmat = np.stack([t[0] for t in tabs])
        Cvec = np.array([t[1] for t in tabs])
        idx = np.searchsorted(up, prev)
        Pj = Pp * Cvec[idx]
        if r >= 1:
            keep = Pj >= tau
            amb_w += float(w[np.abs(Pj - tau) <= 4e-6 * tau].sum())
        else:
            keep = np.ones(len(Pj), dtype=bool)
        w, Pj, idx = w[keep], Pj[keep], idx[keep]
        wexp = w[:, None] * Mmat[idx]
        A.append(float(wexp.sum()))
        sel = wexp > 1e-13
        pruned += float(wexp[~sel].sum())
        nxt = np.broadcast_to(W.cand_tok[r].astype(np.int64), wexp.shape)
        Pp = np.broadcast_to(Pj[:, None], wexp.shape)[sel]
        prev = nxt[sel]
        w = wexp[sel]
        if len(w) == 0:
            A += [0.0] * (K - 1 - r)
            break
    A = np.array(A + [0.0])
    pc = np.array([A[j] - A[j + 1] for j in range(K + 1)])
    return pc, A, amb, amb_w, pruned


def df_sample_test(pb, W, K, N, P, seed, rule, tau, cpar=0.2):
    import _dgxi_q4m as q
    return q.df_sample_test(np.ascontiguousarray(pb.astype(np.uint16)), np.ascontiguousarray(W.cand_tok), np.ascontiguousarray(W.cand_val),
                            np.ascontiguousarray(W.g_b.astype(np.uint16)), np.ascontiguousarray(W.pred_b.astype(np.uint16)),
                            np.ascontiguousarray(W.succ_b.astype(np.uint16)), np.ascontiguousarray(W.anchors), int(K), int(N),
                            temperature=P.get("temperature", 1.0), top_k=P.get("top_k", 0), top_p=P.get("top_p", 1.0), min_p=P.get("min_p", 0.0), seed=int(seed),
                            rule=int(rule), tau=float(tau), cpar=float(cpar))


def run_case(rec, name, K, V, W, plog, P, N, seed, tau, rule=RULE_P1, fam="synthA", qeqp=False, cpar=0.2):
    L = K + 2
    pb, pv = bf16(plog[:L])
    pp, amb = [], False
    for r in range(L):
        p, a1 = proc(pv[r], P)
        amb |= a1
        pp.append(p)
    pp = np.array(pp)
    o = df_sample_test(pb, W, K, N, P, seed, rule, tau, cpar)
    h1, h2, hc, h3, hn = (o[k].astype(np.float64) for k in ("h1", "h2", "hc", "h3", "hn"))
    hc = hc[:K + 1]
    n = int(h1.sum())
    assert int(h2.sum()) == n and int(hc.sum()) == n
    s1, d1, pv1 = sc.chi2_gof(h1, pp[0])
    tv1 = 0.5 * np.abs(h1 / n - pp[0]).sum()
    pair = np.outer(pp[0], pp[1])
    s2, d2, pv2 = sc.chi2_gof(h2, pair)
    tv2 = 0.5 * np.abs(h2 / n - pair).sum()
    lim1 = 4.0 / math.sqrt(n)
    lim2 = 4.0 / math.sqrt(n) * max(1.0, float(np.sqrt(pair).sum()) / 5.0)
    kw = dict(p_first=pv1, tv_first=tv1, lim_first=lim1, p_pair=pv2, tv_pair=tv2, lim_pair=lim2, rule=rule, tau=tau, K=K,
              mean_n=float((hn[:K + 1] * np.arange(K + 1)).sum() / max(hn.sum(), 1)))
    tv_ok = tv1 <= lim1 and tv2 <= lim2
    n3 = int(h3.sum())
    if n3 >= 2000:  # third token given (cycle 1 rejected row 1, cycle 2 accepted row 1): exactly p_2, prefix independent in the synthetic rows
        s3, d3, pv3 = sc.chi2_gof(h3, pp[2])
        tv3 = 0.5 * np.abs(h3 / n3 - pp[2]).sum()
        lim3 = 4.0 / math.sqrt(n3)
        kw.update(p_y3=pv3, tv_y3=tv3, lim_y3=lim3, n_y3=n3)
        tv_ok &= tv3 <= lim3
    ambw = 0.0
    if rule == RULE_P1:
        pc, A, amb2, ambw, pruned = count_dist_rule(W, pp, K, P, tau)
        if ambw > 1e-5 or pruned > 1e-6:
            return None  # redraw: a threshold sits within float noise of a chain, or too much mass pruned
        amb |= amb2
        sc_, dc, pvc = sc.chi2_gof(hc, pc)
        tvc = 0.5 * np.abs(hc / n - pc).sum()
        tvc_lim = lim1
        if qeqp:  # q == p: rejection only at float rounding: the count cell is checked as a TV bound
            pvc = None
            tvc_lim = 1e-4 + 5.0 * math.sqrt(max(1.0 - float(pc.max()), 0.0) / n)  # the rare-rejection mass (bf16 rounding of p) is a Poisson count
        tv_ok &= tvc <= tvc_lim
        kw.update(tv_count=tvc, exact_mean_c=float((pc * (np.arange(K + 1) + 1)).sum()), mean_c=float((hc * (np.arange(K + 1) + 1)).sum() / n), alpha1=float(A[1]))
        if pvc is not None:
            kw["p_count"] = pvc
    kw.update(tv_ok=tv_ok, ambiguous=int(amb), amb_mass=ambw)
    ok = tv_ok and pv1 > 1e-12 and pv2 > 1e-12
    rec(f"{fam} {name} K={K} tau={tau} rule={rule} (N={n})", ok if rule == RULE_P1 else True, family=fam, **kw)
    return tv_ok


def retry(rec, tries, fn):
    for t in range(tries):
        r = fn(t)
        if r is not None:
            return r
    rec("synthA: case could not be drawn without a threshold ambiguity", False, family="")
    return False


def check_synth(rec, N, seed0):
    rng = np.random.default_rng(20261208)
    V = 50
    seed = [seed0]

    def nxt():
        seed[0] += 1
        return seed[0]

    taus = [0.1, 0.3, 0.6]
    T1 = dict(temperature=1.0)
    ti = [0]

    def tau():
        ti[0] += 1
        return taus[ti[0] % 3]

    def case(name, K, mkW, mkp, P, qeqp=False, tau_=None):
        tt = tau() if tau_ is None else tau_

        def go(t):
            W = mkW()
            pl = mkp(W)
            return run_case(rec, name, K, V, W, pl, P, N, nxt(), tt, qeqp=qeqp)
        return retry(rec, 12, go)

    for K in (2, 3, 4, 5):  # a deliberately bad drafter (q unrelated to p), the walk's q depends on the previous draft
        for tt in ((0.1, 0.3, 0.6) if K in (3, 5) else (None,)):
            case("q random (bad drafter), prev-dependent", K, lambda K=K: Walk(rng, V, K + 2, 0.5), lambda W, K=K: rows_of(rng, K + 2, V, "normal"), T1, tau_=tt)
    for K in (3, 5):
        case("q random, prev-independent", K, lambda K=K: Walk(rng, V, K + 2, 0.5, prev_dep=False), lambda W, K=K: rows_of(rng, K + 2, V, "normal"), T1)

    def qeqp_rows(W, K):
        pl = np.full((K + 2, V), -np.inf, dtype=np.float32)
        for r in range(K + 2):
            pl[r, W.cand_tok[r]] = W.scores(r, 0)
        return pl
    for K in (2, 3, 5):
        case("q == p (bf16 rounding of p)", K, lambda K=K: Walk(rng, V, K + 2, 0.5, prev_dep=False), lambda W, K=K: qeqp_rows(W, K), T1, qeqp=True, tau_=0.3 if K != 5 else 0.6)

    def disjoint(W, K):
        pl = rows_of(rng, K + 2, V, "normal")
        for r in range(K + 2):
            pl[r, W.cand_tok[r]] = -np.inf
        return pl
    case("q disjoint from p", 3, lambda: Walk(rng, V, 5, 0.5), lambda W: disjoint(W, 3), T1)
    for K in (2, 4):
        case("q peaked, p flat", K, lambda K=K: Walk(rng, V, K + 2, 0.5, peak=4.0), lambda W, K=K: rows_of(rng, K + 2, V, "flat"), T1)
        case("q flat, p peaked", K, lambda K=K: Walk(rng, V, K + 2, 0.2, peak=0.1), lambda W, K=K: rows_of(rng, K + 2, V, "peaked"), T1)
    for K in (2, 3):
        case("sparse p", K, lambda K=K: Walk(rng, V, K + 2, 0.5), lambda W, K=K: rows_of(rng, K + 2, V, "sparse"), T1)
    for K in (3, 4, 5):  # q close to p (moderate acceptance) with a variable width: the count law, the pair and the third token are all informative
        for sc_, sg, tt in ((0.3, 1.0, 0.1), (0.4, 1.0, 0.3), (0.4, 2.0, 0.1), (0.5, 0.5, 0.3), (0.3, 0.5, 0.6)):
            if K == 4 and tt == 0.6:
                continue
            case(f"q close to p (scale {sc_}, noise {sg})", K, lambda sc_=sc_, K=K: Walk(rng, V, K + 2, sc_, peak=1.0),
                 lambda W, K=K, sg=sg: close_rows(rng, W, K, V, sg), T1, tau_=tt)
    params = [dict(temperature=0.7), dict(temperature=1.3, top_k=10), dict(temperature=1.0, top_p=0.9), dict(temperature=0.8, top_k=20, top_p=0.95),
              dict(temperature=1.0, min_p=0.05), dict(temperature=0.6, top_k=5, min_p=0.1), dict(temperature=1.0, top_p=0.95, top_k=20),
              dict(temperature=2.0, top_p=0.5), dict(temperature=1.0, top_k=1), dict(temperature=1.0, top_k=3)]
    for P in params:
        for K in (3, 5):
            def mkW(K=K):
                return Walk(rng, V, K + 2, 0.5)

            def go(t, P=P, K=K):
                for _ in range(30):  # redraw rows whose keep decision sits within float noise of a threshold (the numpy port and the device may differ there)
                    W = mkW()
                    pl = rows_of(rng, K + 2, V, "normal")
                    pv = bf16(pl)[1]
                    amb = any(proc(pv[r], P)[1] for r in range(K + 2))
                    amb |= any(W.q16(r, int(p0), P)[1] for r in range(K) for p0 in ([W.anchors[0]] if r == 0 else W.cand_tok[r - 1]))
                    if not amb:
                        break
                return run_case(rec, f"q random, {P}", K, V, W, pl, P, N, nxt(), tau())
            retry(rec, 12, go)


def close_rows(rng, W, K, V, sigma=0.6):
    """p rows near the walk's q: the candidates' scores (as seen from the anchor) plus noise, a low floor elsewhere; acceptance is moderate and cycle 2 accepts often."""
    pl = (rng.standard_normal((K + 2, V)) * 0.3 - 3.0).astype(np.float32)
    for r in range(K + 2):
        pl[r, W.cand_tok[r]] = W.scores(r, int(W.anchors[0])) + rng.standard_normal(16) * sigma
    return pl


NEG_ITERS = 18
# configurations of the two weak controls that the power scan (negscan, N = 200000, rows in docs/a3) found informative; the final run draws NEW seeds at 8x the N
NEG_PICK = {RULE_HYST: (4, 15, 16), RULE_LATER: (0, 1, 4)}


def neg_config(rng, V, it):
    """configuration number `it` of the scan / control families: K = 5, a walk with a small score spread (so that the width varies), p rows near q"""
    K = 5
    scale = [0.3, 0.4, 0.5][it % 3]
    peak = [0.8, 1.5, 2.5][(it // 3) % 3]
    sigma = [0.5, 1.0, 2.0][(it // 2) % 3]
    W = Walk(rng, V, K + 2, scale, peak=peak)
    pl = close_rows(rng, W, K, V, sigma)
    tau = [0.03, 0.08, 0.2, 0.4][it % 4]
    cpar = [0.4, 0.55, 0.7][it % 3]
    return K, W, pl, tau, cpar, dict(scale=scale, peak=peak, sigma=sigma)


def scan_neg(rec, N, seed0):
    """power probe of the two weak negative controls (not a gate): prints the p-values per configuration"""
    rng = np.random.default_rng(20261210)
    V = 50
    seed = seed0
    for rule in (RULE_HYST, RULE_LATER):
        for it in range(NEG_ITERS):
            K, W, pl, tau, cpar, info = neg_config(rng, V, it)
            seed += 1
            pb, pv = bf16(pl[:K + 2])
            o = df_sample_test(pb, W, K, N, dict(temperature=1.0), seed, rule, tau, cpar)
            pp = np.array([proc(pv[r], dict(temperature=1.0))[0] for r in range(K + 2)])
            h1, h2, h3, hn = (o[k].astype(np.float64) for k in ("h1", "h2", "h3", "hn"))
            p1 = sc.chi2_gof(h1, pp[0])[2]
            p2 = sc.chi2_gof(h2, np.outer(pp[0], pp[1]))[2]
            n3 = h3.sum()
            p3 = sc.chi2_gof(h3, pp[2])[2] if n3 >= 2000 else float("nan")
            print(f"SCAN rule={rule} it={it} scale={info['scale']} peak={info['peak']} sigma={info['sigma']} tau={tau} c={cpar}: n-hist {np.round(hn[1:K + 1] / hn.sum(), 3).tolist()} "
                  f"n_y3={int(n3)} p_first={p1:.3g} p_pair={p2:.3g} p_y3={p3:.3g}", flush=True)


def check_neg(rec, N, seed0):
    """negative controls: every one of them must be detected (see the module docstring)"""
    rng = np.random.default_rng(20261209)
    V = 50
    seed = [seed0]

    def nxt():
        seed[0] += 1
        return seed[0]
    print("-- negative control ctrl_qd: verify d_j iff q_j(d_j) >= c (uses the draft's own q)", flush=True)
    for K, cpar in ((3, 0.2), (3, 0.3), (5, 0.2)):
        W = Walk(rng, V, K + 2, 0.5, peak=1.5)
        pl = close_rows(rng, W, K, V, 1.0)
        run_case(rec, f"q(d) rule c={cpar}", K, V, W, pl, dict(temperature=1.0), N, nxt(), 0.1, rule=RULE_QD, fam="ctrl_qd", cpar=cpar)
    rng2 = np.random.default_rng(20261210)  # the scan's stream: the same configurations, new seeds, 8x the N
    for rule, fam, desc in ((RULE_HYST, "ctrl_hyst", "second cycle's width capped by the first cycle's (hysteresis)"),
                            (RULE_LATER, "ctrl_later", "drop row n when row n + 1's max q < c (a later row of the draft chain)")):
        print(f"-- negative control {fam}: {desc}", flush=True)
        rng2 = np.random.default_rng(20261210)
        for r_ in (RULE_HYST, RULE_LATER):
            for it in range(NEG_ITERS):
                K, W, pl, tau, cpar, info = neg_config(rng2, V, it)
                if r_ == rule and it in NEG_PICK[rule]:
                    run_case(rec, f"config {it} ({info})", K, V, W, pl, dict(temperature=1.0), N, nxt(), tau, rule=rule, fam=fam, cpar=cpar)


# ------------------------------------------------------------------------------------------------ engine level
def mk(a):
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    if a.dv_order:
        print("draft order:", eng.set_draft_order(a.dv_order), "ids", flush=True)
    eng.df_load(a.ckpt)
    print("drafter loaded", eng.df_info(), flush=True)
    q.set_dflash_default(True)
    return q, eng


def compare(rec, tag, a, b, lab, params, N, n_tok, fam):
    for j in range(n_tok):
        ha, hb = np.bincount(a[:, j], minlength=V_FULL), np.bincount(b[:, j], minlength=V_FULL)
        stat, dof, pv = sc.chi2_two_sample(ha, hb)
        rec(f"{tag} token {j}: {lab} vs non-spec (N={N}, {params})", True, family=fam, chi2=stat, dof=dof, pvalue=pv, support=int((ha > 0).sum()))
    for j in range(n_tok - 1):  # pairs (t, t + 1): they straddle cycle boundaries
        pa, pb = a[:, j] * V_FULL + a[:, j + 1], b[:, j] * V_FULL + b[:, j + 1]
        u = np.unique(np.concatenate([pa, pb]))
        ha = np.array([(pa == x).sum() for x in u])
        hb = np.array([(pb == x).sum() for x in u])
        stat, dof, pv = sc.chi2_two_sample(ha, hb)
        rec(f"{tag} pair ({j},{j + 1}): {lab} vs non-spec (N={N})", True, family=fam, chi2=stat, dof=dof, pvalue=pv, cells=len(u))


E2E_PLAN = [
    # (prompt, params)
    ("chat1", dict(temperature=1.0, top_k=20)),
    ("code2", dict(temperature=1.0, top_k=20)),
    ("chat1", dict(temperature=0.7, top_p=0.9)),
    ("code2", dict(temperature=1.3, top_k=50, min_p=0.02)),
    ("chat1", dict(temperature=1.0, top_p=0.95, top_k=20)),
    ("code2", dict(temperature=0.6, top_k=0, top_p=0.8)),
]


def check_e2e(q, E, rec, prompts, N, n_tok, only=None, lab="adaptive DFlash"):
    q.set_dflash_default(True)
    t_all = time.time()
    for pi, (pname, params) in enumerate(E2E_PLAN):
        if only is not None and pi not in only:
            continue
        ids = prompts[pname][0]
        t0 = time.time()
        ref = gen_arm(E, ids, "non", N, n_tok, 0, params, 10_000_000 + 1_000_000 * pi)  # gen_arm adds 1000003 for the non-spec arm: [1e7 + 1e6 pi + 1000003, + N)
        print(f"  [{pname} {params}] non-spec arm {N} gens {time.time() - t0:.0f}s", flush=True)
        t0 = time.time()
        res = gen_arm(E, ids, "spec", N, n_tok, 0, params, 500_000_000 + 1_000_000 * pi)  # k = 0: the adaptive width; seeds [5e8 + 1e6 pi, + N): disjoint from the other arm
        st = E.e.spec_stats()
        rec(f"e2e {pname} {params}: the adaptive arm really drafted with DFlash (spec_stats df = 1)", st["df"] == 1.0, family="")
        print(f"  [{pname} {params}] {lab} {N} gens {time.time() - t0:.0f}s (total {time.time() - t_all:.0f}s) last-gen tok/cycle {st['tok_per_cycle']:.2f} rows/cycle "
              f"{st['rows'] / max(st['cycles'], 1):.2f}", flush=True)
        compare(rec, f"e2e {pname}", res, ref, lab, params, N, n_tok, "e2e")


def check_extra(q, E, rec, model, N, n_tok):
    from server.model_select import make_tok, make_template
    q.set_dflash_default(True)
    tok = make_tok(model)
    tpl = make_template(model, tok)
    ids = [int(x) for x in tpl.prompt_ids([{"role": "user", "content": "Pick one random English word and reply with only that word."}], enable_thinking=False)]
    params = dict(temperature=1.3, top_k=0, top_p=0.95, min_p=0.01, presence_penalty=0.8, frequency_penalty=0.8, repetition_penalty=1.1)
    ref = gen_arm(E, ids, "non", N, n_tok, 0, params, 20_000_000)
    res = gen_arm(E, ids, "spec", N, n_tok, 0, params, 600_000_000)
    st = E.e.spec_stats()
    rec("e2e_extra rand_word: the adaptive arm drafted with DFlash (spec_stats df = 1)", st["df"] == 1.0)
    compare(rec, "e2e_extra rand_word", res, ref, "adaptive DFlash", params, N, n_tok, "extra")


def check_seed(q, E, eng, rec, prompts, n=64):
    q.set_dflash_default(True)
    for nm in ("chat1", "code2"):
        ids = prompts[nm][0]
        kw = dict(temperature=0.9, top_k=40, top_p=0.95, seed=4242)
        a = list(map(int, E.generate_spec(ids, n, [], 0, **kw)))
        st = eng.spec_stats()
        rec(f"seed {nm}: the sampled request drafts with DFlash (spec_stats df = 1)", st["df"] == 1.0)
        rpc = st["rows"] / max(st["cycles"], 1)
        b = list(map(int, E.generate_spec(ids, n, [], 0, **kw)))
        c = list(map(int, E.generate_spec(ids, n, [], 0, graph=False, **kw)))
        d = list(map(int, E.generate_spec(ids, n, [], 0, **dict(kw, seed=4243))))
        f3 = list(map(int, E.generate_spec(ids, n, [], 3, **kw)))
        rec(f"seed {nm}: adaptive sampled width engaged (rows per cycle {rpc:.2f} != 4)", abs(rpc - 4.0) > 1e-9, rows_per_cycle=rpc)
        rec(f"seed {nm}: adaptive same seed twice identical ({n} tokens)", a == b)
        rec(f"seed {nm}: adaptive graph == eager", a == c)
        rec(f"seed {nm}: adaptive different seed differs", a != d)
        rec(f"seed {nm}: fixed k=3 same seed, different stream is allowed (informational)", True, same_as_fixed=int(a == f3))
        for T in (2, 3, 6):  # a pinned verify width is still exact (the stream differs, deterministic)
            eng.df_force_t(T)
            try:
                x1 = list(map(int, E.generate_spec(ids, n, [], 0, **kw)))
                x2 = list(map(int, E.generate_spec(ids, n, [], 0, **kw)))
            finally:
                eng.df_force_t(0)
            rec(f"seed {nm}: pinned T={T} same seed twice identical", x1 == x2)
        h = list(map(int, E.generate_spec(ids, n, [], 0, temperature=0.0, top_k=20, seed=1)))
        ref = list(map(int, E.generate_fast(ids, n, [])))
        rec(f"seed {nm}: temperature 0 (adaptive greedy) == generate_fast ({n} tokens)", h == ref)


def check_speed(q, eng, rec, prompts, reps, n=256, dv=65536, params=None):
    params = params or dict(temperature=1.0, top_p=0.95, top_k=20)
    q.set_dflash_default(True)
    kq = int(eng.df_adapt_kq(True))
    print(f"sampled adaptive kq = {kq}", flush=True)

    def one(ids, k, seed):
        out = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, True, True, n, list(STOP), 1024, params["temperature"], params["top_k"], params["top_p"],
                                                 0.0, 1.0, 0.0, 0.0, seed, dv)]
        st = eng.spec_stats()
        c = max(st["cycles"], 1)
        assert st["df"] == 1.0, "speed gate: the request did not draft with DFlash"
        return dict(tok_s=(len(out) - 1) / st["ms_cycles"] * 1000.0, tok_per_round=st["tok_per_cycle"], rows=st["rows"] / c, ms_per_cycle=st["ms_cycles"] / c, n=len(out),
                    toks=len(out) - 1, ms=st["ms_cycles"])

    first = next(iter(prompts.values()))[0]
    one(first, 3, 1)
    for T in range(2, kq + 2):  # capture every sampled (T, kq) graph
        eng.df_force_t(T)
        one(first, 0, 1)
    eng.df_force_t(0)
    one(first, 0, 1)
    res = []
    for nm, (ids, kind) in prompts.items():
        runs = dict(fixed=[], adapt=[])
        for r in range(reps):
            for lab, k in (("fixed", 3), ("adapt", 0)) if r % 2 == 0 else (("adapt", 0), ("fixed", 3)):
                runs[lab].append(one(ids, k, 100 + r))  # same seed per pair index: both arms see the same Philox stream family
        med = {lab: sorted(v, key=lambda x: x["tok_s"])[len(v) // 2] for lab, v in runs.items()}
        gain = 100.0 * (med["adapt"]["tok_s"] / med["fixed"]["tok_s"] - 1.0)
        pooled = {lab: sum(x["toks"] for x in v) / sum(x["ms"] for x in v) * 1000.0 for lab, v in runs.items()}  # all repetitions together: tokens / decode time
        pooled_gain = 100.0 * (pooled["adapt"] / pooled["fixed"] - 1.0)
        pg = [100.0 * (b["tok_s"] / a_["tok_s"] - 1.0) for a_, b in zip(runs["fixed"], runs["adapt"])]
        res.append(dict(prompt=nm, fixed=med["fixed"], adapt=med["adapt"], gain=gain, pooled_gain=pooled_gain, pooled=pooled, pair_gains=pg, runs={k: [x["tok_s"] for x in v] for k, v in runs.items()},
                        tok_pooled=dict(fixed=sum(x["n"] for x in runs["fixed"]), adapt=sum(x["n"] for x in runs["adapt"]))))
        print(f"[{nm}] fixed3 {med['fixed']['tok_s']:.1f} tok/s ({med['fixed']['tok_per_round']:.2f} tok/round, {med['fixed']['ms_per_cycle']:.2f} ms/cyc)   adaptive "
              f"{med['adapt']['tok_s']:.1f} ({med['adapt']['tok_per_round']:.2f} tok/round, {med['adapt']['rows']:.2f} rows, {med['adapt']['ms_per_cycle']:.2f} ms/cyc)   gain "
              f"{gain:+.1f} % (pooled {pooled_gain:+.1f} %)  pairs {[round(x, 1) for x in pg]}", flush=True)
    g = [r["gain"] for r in res]
    print(f"==== sampled adaptive vs fixed k = 3 (kq {kq}, tau {os.environ.get('DGXI_DF_TAU_SAMPLED', os.environ.get('DGXI_DF_TAU', '0.3'))}): mean of per-prompt gains "
          f"{statistics.mean(g):+.1f} %, min {min(g):+.1f} %, max {max(g):+.1f} %", flush=True)
    pgs = [r["pooled_gain"] for r in res]
    print(f"==== pooled over repetitions: mean of per-prompt gains {statistics.mean(pgs):+.1f} %, min {min(pgs):+.1f} %, max {max(pgs):+.1f} %", flush=True)
    return dict(kq=kq, rows=res, mean_gain=statistics.mean(g), mean_pooled_gain=statistics.mean(pgs), env={k: v for k, v in os.environ.items() if k.startswith("DGXI_DF")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--n-synth", type=int, default=400000)
    ap.add_argument("--n-neg", type=int, default=1600000)
    ap.add_argument("--n-extra", type=int, default=3000)
    ap.add_argument("--n-tok", type=int, default=7)
    ap.add_argument("--e2e-only", default="")
    ap.add_argument("--max-seq", type=int, default=16384)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prompts", default="strata128,chat1,code2,strata8k")
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--synth-seed", type=int, default=31000)
    a = ap.parse_args()
    modes = a.mode.split(",")
    rec = Rec()
    t0 = time.time()
    extra = {}
    fams_must_pass = []
    if all(m in ("synth", "neg", "negscan") for m in modes):
        import _dgxi_q4m  # noqa: F401  (the seam needs no engine)
        if "synth" in modes:
            check_synth(rec, a.n_synth, a.synth_seed)
            fams_must_pass.append("synthA")
        if "negscan" in modes:
            scan_neg(rec, a.n_neg, a.synth_seed + 9000)
        if "neg" in modes:
            check_neg(rec, a.n_neg, a.synth_seed + 5000)
        import _dgxi_q4m as _q
        _c = [int(x) for x in _q.sampler_counts()]
        rec("K2 sampler lanes: no fallback in the df synth seam", _c[1] == 0, chain=_c[0], fallback=_c[1])
    else:
        from a1_gates import get_prompts
        if os.environ.get("DGXI_DF_SAMPLED") != "1":  # without it sampled requests draft with MTP and every engine gate here would measure the wrong drafter (found in the first A3 windows)
            sys.exit("a3_gates: engine modes need DGXI_DF_SAMPLED=1 (sampled requests use DFlash only with it)")
        q, eng = mk(a)
        E = Eng(eng)
        names = sorted(set(["chat1", "code2"] + a.prompts.split(",")))
        prompts = get_prompts(a.model, names)
        if "seed" in modes:
            check_seed(q, E, eng, rec, prompts)
        if "e2e" in modes:
            only = {int(x) for x in a.e2e_only.split(",") if x} or None
            check_e2e(q, E, rec, prompts, a.n, a.n_tok, only)
            fams_must_pass.append("e2e")
        if "extra" in modes:
            check_extra(q, E, rec, a.model, a.n_extra, a.n_tok)
            fams_must_pass.append("extra")
        if "speed" in modes:
            pr = {k: prompts[k] for k in a.prompts.split(",") if k in prompts}
            extra["speed"] = check_speed(q, eng, rec, pr, a.reps, dv=65536)
    holm = rec.holm()
    for fam, h in holm.items():
        if fam.startswith("ctrl_"):
            detected = not h["passed"]
            print(f"HOLM {fam}: m={h['m']} smallest p={h['smallest_p']:.3g} threshold={h['holm_threshold_smallest']:.3g} rejected={len(h['rejected'])} tv_failures={len(h['tv_failures'])} "
                  f"-> {'DETECTED (the test has power)' if detected else 'NOT DETECTED'}", flush=True)
            rec(f"negative control {fam} is detected by the distribution test", detected, smallest_p=h["smallest_p"] or 0.0, n_rejected=len(h["rejected"]), n_tv=len(h["tv_failures"]))
        else:
            print(f"HOLM {fam}: m={h['m']} smallest p={h['smallest_p']:.3g} threshold={h['holm_threshold_smallest']:.3g} rejected={len(h['rejected'])} tv_failures={len(h['tv_failures'])} "
                  f"-> {'PASS' if h['passed'] else 'FAIL'}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(rows=rec.rows, holm=holm, **extra), open(a.out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    bad = [r for r in rec.rows if not r["ok"] and not r["family"].startswith("ctrl_")] + [h for f, h in holm.items() if not f.startswith("ctrl_") and not h["passed"]]
    print(f"==== {len(rec.rows)} rows, {len(bad)} failures in {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
