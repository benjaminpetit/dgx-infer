#!/usr/bin/env python3
"""S3 gates: sampled DFlash2 drafting + exact rejection sampling (docs/qwen4_dflash_plan.md S3, docs/qwen4_results.md "S3").

Limits and the multiple-testing rule are fixed here BEFORE the first measurement and are not changed afterwards:
  * Every distribution test is a chi-square p-value (goodness of fit against the exact closed form for synthetic rows, two-sample against the non-speculative
    sampler end to end), plus the total-variation limits of Q5 / M1 (TV <= 4 / sqrt(N), pair TV scaled by the noise floor).
  * Family-wise error control by Holm-Bonferroni at ALPHA = 0.01 over all p-values of a family (family "synth": every p of the synthetic cases; family "e2e":
    every p of the end-to-end arms; family "extra": the penalty prompt). A family passes when Holm rejects nothing, i.e. its smallest p >= ALPHA / m, and every
    TV limit holds. (M1 used a per-test p > 1e-3 and had one marginal failure in 138 tests; this is the rule the M1 review asked for.)
  * Cases that need deliberately bad drafters, q == p, disjoint support, sampling-parameter variants and k = 1..7 are listed in check_synth.

  synth    PRODUCTION kernels (df_walk_sample + sample_rows + spec_accept_samp) through _dgxi_q4m.df_sample_test on synthetic rows
  e2e      first tokens of N sampled generations: DFlash k (fixed) against non-speculative samp_token, two-sample chi-square
  extra    the all-parameters prompt (penalties) the same way
  seed     same seed twice identical, graph == eager, different seed differs, temperature 0 == generate_fast
  speed    sampled tok/s and tokens per cycle: DFlash k = 2..5 against MTP (M1 off, today's default), recipe sampling parameters
  greedy   greedy token dump (DFlash and MTP), for the bitwise comparison against the S2 build (q4m_m1_gates.py --compare)
usage: s3_gates.py MODE[,MODE] --model /model --ckpt /ckpt [--dv-order FILE] [--out FILE]"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "eval", "spec"))
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_cuda"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
import samp_checks as sc  # noqa: E402
from q4m_m1_gates import Eng, bf16, gen_arm, proc, rows_of  # noqa: E402
from q4m_spec_bench import STOP, build_prompts  # noqa: E402

V_FULL = 248320
ALPHA = 0.01


class Rec:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, family="", **kw):
        row = dict(name=name, ok=bool(ok), family=family)
        for k, v in kw.items():
            row[k] = float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer,)) else v)
        self.rows.append(row)
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps({k: v for k, v in kw.items() if isinstance(v, (int, float))})[:300], flush=True)

    def holm(self):
        out = {}
        for fam in sorted({r["family"] for r in self.rows if r["family"]}):
            ps = []
            for r in self.rows:
                if r["family"] != fam:
                    continue
                for key in ("p_first", "p_pair", "p_count", "pvalue"):
                    if key in r and r[key] is not None:
                        ps.append((r[key], r["name"], key))
            ps.sort()
            m = len(ps)
            rejected = [(p, n, k) for i, (p, n, k) in enumerate(ps) if p <= ALPHA / (m - i)]
            # Holm: step down; stop at the first non-rejection
            rej = []
            for i, (p, n, k) in enumerate(ps):
                if p <= ALPHA / (m - i):
                    rej.append((p, n, k))
                else:
                    break
            tv_bad = [r["name"] for r in self.rows if r["family"] == fam and not r.get("tv_ok", True)]
            out[fam] = dict(m=m, alpha=ALPHA, smallest_p=ps[0][0] if ps else None, smallest_where=ps[0][1:] if ps else None, holm_threshold_smallest=ALPHA / max(m, 1),
                            rejected=rej, tv_failures=tv_bad, passed=(not rej) and not tv_bad, n_p_below_1e3=sum(1 for p in ps if p[0] < 1e-3))
        return out


# ------------------------------------------------------------------------------------------------ synthetic walk model (numpy)
class Walk:
    """pred / succ [V][256], g [L][256], cand_tok [L][16], cand_val [L][16] (bf16-valued where the kernel reads bf16), anchors [2]."""

    def __init__(self, rng, V, L, scale, prev_dep=True, peak=1.5):
        self.V, self.L = V, L
        pred = rng.standard_normal((V, 256)) * scale
        if not prev_dep:
            pred[:] = pred[0]
        succ = rng.standard_normal((V, 256)) * scale
        g = rng.standard_normal((L, 256)) * scale
        self.pred_b, self.pred = bf16(pred)
        self.succ_b, self.succ = bf16(succ)
        self.g_b, self.g = bf16(g)
        self.cand_tok = np.stack([rng.permutation(V)[:16] for _ in range(L)]).astype(np.int32)
        self.cand_val = (-np.sort(-rng.standard_normal((L, 16)) * peak, axis=1)).astype(np.float32)
        self.anchors = np.array([int(rng.integers(0, V)), int(rng.integers(0, V))], dtype=np.int32)
        self.prev_dep = prev_dep

    def scores(self, row, prev):
        pg = (self.pred[prev] * self.g[row]).astype(np.float32)
        dots = np.array([np.float32((pg * self.succ[c]).sum(dtype=np.float32)) for c in self.cand_tok[row]], dtype=np.float32)
        return (self.cand_val[row] + dots).astype(np.float32)

    def q16(self, row, prev, P):
        q, amb = proc(self.scores(row, prev).astype(np.float32), P)
        return q, amb

    def qvec(self, row, prev, P):
        q16, amb = self.q16(row, prev, P)
        qt = np.zeros(self.V)
        qt[self.cand_tok[row]] = q16
        return qt, amb


def count_dist(W, pp, K, P):
    """exact distribution of the number of accepted drafts of the first cycle (cycle starting at row 0): A_j = P(accepted >= j) by the DP over the previous
    draft token; the drafter's q depends on it (autoregressive walk)."""
    amb = False
    w = {int(W.anchors[0]): 1.0}
    A = [1.0]
    for r in range(K):
        nw = {}
        for prev, wt in w.items():
            q, a = W.qvec(r, prev, P)
            amb |= a
            m = np.minimum(q, pp[r])
            for t in W.cand_tok[r]:
                if m[t] > 0:
                    nw[int(t)] = nw.get(int(t), 0.0) + wt * m[t]
        w = nw
        A.append(sum(w.values()))
    pc = np.array([A[j] - A[j + 1] if j < K else A[K] for j in range(K + 1)])
    return pc, np.array(A), amb


def run_case(rec, name, K, V, W, plog, P, N, seed, fam="synth"):
    L = K + 2
    pb, pv = bf16(plog[:L])
    pp, amb = [], False
    for r in range(L):
        p, a1 = proc(pv[r], P)
        amb |= a1
        pp.append(p)
    pp = np.array(pp)
    o = df_sample_test(pb, W, K, N, P, seed)
    h1, h2, hc = o["h1"].astype(np.float64), o["h2"].astype(np.float64), o["hc"].astype(np.float64)[:K + 1]
    n = int(h1.sum())
    assert int(h2.sum()) == n and int(hc.sum()) == n
    s1, d1, pv1 = sc.chi2_gof(h1, pp[0])
    tv1 = 0.5 * np.abs(h1 / n - pp[0]).sum()
    pair = np.outer(pp[0], pp[1])
    s2, d2, pv2 = sc.chi2_gof(h2, pair)
    tv2 = 0.5 * np.abs(h2 / n - pair).sum()
    lim1 = 4.0 / math.sqrt(n)
    lim2 = 4.0 / math.sqrt(n) * max(1.0, float(np.sqrt(pair).sum()) / 5.0)
    pc, A, amb2 = count_dist(W, pp, K, P)
    sc_, dc, pvc = sc.chi2_gof(hc, pc)
    tvc = 0.5 * np.abs(hc / n - pc).sum()
    tvc_lim = lim1
    if float(A[1:].min()) > 1 - 1e-6 and K >= 1 and pc[:K].sum() < 1e-5:  # q == p: rejection only at float rounding: a point-mass cell, checked as a TV bound
        pvc = None
        tvc_lim = 1e-4
    tv_ok = tv1 <= lim1 and tv2 <= lim2 and tvc <= tvc_lim
    kw = dict(p_first=pv1, tv_first=tv1, lim_first=lim1, p_pair=pv2, tv_pair=tv2, lim_pair=lim2, tv_count=tvc, alpha1=float(A[1]), tv_ok=tv_ok,
              mean_c=float((hc * (np.arange(K + 1) + 1)).sum() / n), exact_mean_c=float((pc * (np.arange(K + 1) + 1)).sum()), ambiguous=int(amb or amb2))
    if pvc is not None:
        kw["p_count"] = pvc
    rec(f"synth {name} K={K} (N={n})", tv_ok and pv1 > 1e-12 and pv2 > 1e-12, family=fam, **kw)
    return tv_ok


def df_sample_test(pb, W, K, N, P, seed):
    import _dgxi_q4m as q
    return q.df_sample_test(np.ascontiguousarray(pb.astype(np.uint16)), np.ascontiguousarray(W.cand_tok), np.ascontiguousarray(W.cand_val),
                            np.ascontiguousarray(W.g_b.astype(np.uint16)), np.ascontiguousarray(W.pred_b.astype(np.uint16)),
                            np.ascontiguousarray(W.succ_b.astype(np.uint16)), np.ascontiguousarray(W.anchors), int(K), int(N),
                            temperature=P.get("temperature", 1.0), top_k=P.get("top_k", 0), top_p=P.get("top_p", 1.0), min_p=P.get("min_p", 0.0), seed=int(seed))


def check_synth(rec, N):
    rng = np.random.default_rng(20261207)
    V = 50
    seed = [int(os.environ.get("S3_SEED0", "9000"))]

    def nxt():
        seed[0] += 1
        return seed[0]

    T1 = dict(temperature=1.0)
    for K in (1, 2, 3, 4, 5, 6, 7):  # a deliberately bad drafter (q unrelated to p), the walk's q depends on the previous draft, T = 1
        L = K + 2
        run_case(rec, "q random (bad drafter), prev-dependent", K, V, Walk(rng, V, L, 0.5), rows_of(rng, L, V, "normal"), T1, N, nxt())
    for K in (1, 3, 7):  # prev-independent q (rank-1 predecessor table)
        L = K + 2
        run_case(rec, "q random, prev-independent", K, V, Walk(rng, V, L, 0.5, prev_dep=False), rows_of(rng, L, V, "normal"), T1, N, nxt())
    for K in (1, 2, 3, 7):  # q == p: p logits at the candidates are the (prev-independent) realised scores themselves; everything else masked
        L = K + 2
        W = Walk(rng, V, L, 0.5, prev_dep=False)
        pl = np.full((L, V), -np.inf, dtype=np.float32)
        for r in range(L):
            pl[r, W.cand_tok[r]] = W.scores(r, 0)
        run_case(rec, "q == p (bf16 rounding of p)", K, V, W, pl, T1, N, nxt())
    for K in (1, 3):  # disjoint support: acceptance 0
        L = K + 2
        W = Walk(rng, V, L, 0.5)
        pl = rows_of(rng, L, V, "normal")
        for r in range(L):
            pl[r, W.cand_tok[r]] = -np.inf
        run_case(rec, "q disjoint from p", K, V, W, pl, T1, N, nxt())
    for K in (1, 2, 4):  # peaked q (large candidate spread), flat p and the reverse
        L = K + 2
        run_case(rec, "q peaked, p flat", K, V, Walk(rng, V, L, 0.5, peak=4.0), rows_of(rng, L, V, "flat"), T1, N, nxt())
        run_case(rec, "q flat, p peaked", K, V, Walk(rng, V, L, 0.2, peak=0.1), rows_of(rng, L, V, "peaked"), T1, N, nxt())
    for K in (2, 3):  # sparse p (many -inf)
        L = K + 2
        run_case(rec, "sparse p", K, V, Walk(rng, V, L, 0.5), rows_of(rng, L, V, "sparse"), T1, N, nxt())
    params = [dict(temperature=0.7), dict(temperature=1.3, top_k=10), dict(temperature=1.0, top_p=0.9), dict(temperature=0.8, top_k=20, top_p=0.95),
              dict(temperature=1.0, min_p=0.05), dict(temperature=0.6, top_k=5, min_p=0.1), dict(temperature=1.0, top_p=0.95, top_k=20),
              dict(temperature=2.0, top_p=0.5), dict(temperature=1.0, top_k=1), dict(temperature=1.0, top_k=3)]
    for P in params:
        for K in (1, 3):
            for tries in range(30):  # redraw rows whose keep decision sits within float noise of a threshold (the numpy port and the device may differ there)
                L = K + 2
                W = Walk(rng, V, L, 0.5)
                pl = rows_of(rng, L, V, "normal")
                pv = bf16(pl)[1]
                amb = any(proc(pv[r], P)[1] for r in range(L))
                amb |= any(W.q16(r, int(p0), P)[1] for r in range(K) for p0 in ([W.anchors[0]] if r == 0 else W.cand_tok[r - 1]))
                if not amb:
                    break
            run_case(rec, f"q random, {P}", K, V, W, pl, P, N, nxt())


# ------------------------------------------------------------------------------------------------ engine-level
def mk(a):
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    if a.dv_order:
        print("draft order:", eng.set_draft_order(a.dv_order), "ids", flush=True)
    eng.df_load(a.ckpt)
    print("drafter loaded", eng.df_info(), flush=True)
    return q, eng


def compare(rec, tag, a, b, k, params, N, n_tok, fam):
    ok = True
    for j in range(n_tok):
        ha, hb = np.bincount(a[:, j], minlength=V_FULL), np.bincount(b[:, j], minlength=V_FULL)
        stat, dof, pv = sc.chi2_two_sample(ha, hb)
        rec(f"{tag} token {j}: DFlash k={k} vs non-spec (N={N}, {params})", True, family=fam, chi2=stat, dof=dof, pvalue=pv, support=int((ha > 0).sum()))
    pa, pb = a[:, 0] * V_FULL + a[:, 1], b[:, 0] * V_FULL + b[:, 1]
    u = np.unique(np.concatenate([pa, pb]))
    ha = np.array([(pa == x).sum() for x in u])
    hb = np.array([(pb == x).sum() for x in u])
    stat, dof, pv = sc.chi2_two_sample(ha, hb)
    rec(f"{tag} pair (tokens 0,1): DFlash k={k} vs non-spec (N={N})", True, family=fam, chi2=stat, dof=dof, pvalue=pv, cells=len(u))
    return ok


E2E_PLAN = [
    # (prompt, params, [k ...])
    ("chat1", dict(temperature=1.0, top_k=20), [1, 3, 5, 7]),
    ("code2", dict(temperature=1.0, top_k=20), [3, 7]),
    ("chat1", dict(temperature=0.7, top_p=0.9), [3]),
    ("code2", dict(temperature=1.3, top_k=50, min_p=0.02), [3]),
    ("chat1", dict(temperature=1.0, top_p=0.95, top_k=20), [3]),
]


def check_e2e(q, E, rec, prompts, N, n_tok, only=None):
    q.set_dflash_default(True)
    t_all = time.time()
    for pi, (pname, params, ks) in enumerate(E2E_PLAN):
        if only is not None and pi not in only:
            continue
        ids = prompts[pname][0]
        t0 = time.time()
        ref = gen_arm(E, ids, "non", N, n_tok, 0, params, 5000 + 97 * pi)
        print(f"  [{pname} {params}] non-spec arm {N} gens {time.time() - t0:.0f}s", flush=True)
        for k in ks:
            t0 = time.time()
            res = gen_arm(E, ids, "spec", N, n_tok, k, params, 90000 + 1000 * pi + k)
            st = E.e.spec_stats()
            print(f"  [{pname} {params}] DFlash k={k} {N} gens {time.time() - t0:.0f}s (total {time.time() - t_all:.0f}s) last-gen tok/cycle {st['tok_per_cycle']:.2f}", flush=True)
            compare(rec, f"e2e {pname}", res, ref, k, params, N, n_tok, "e2e")


def check_extra(q, E, rec, model, N, n_tok=6):
    from server.model_select import make_tok, make_template
    q.set_dflash_default(True)
    tok = make_tok(model)
    tpl = make_template(model, tok)
    ids = [int(x) for x in tpl.prompt_ids([{"role": "user", "content": "Pick one random English word and reply with only that word."}], enable_thinking=False)]
    params = dict(temperature=1.3, top_k=0, top_p=0.95, min_p=0.01, presence_penalty=0.8, frequency_penalty=0.8, repetition_penalty=1.1)
    ref = gen_arm(E, ids, "non", N, n_tok, 0, params, 777)
    for k in (3,):
        res = gen_arm(E, ids, "spec", N, n_tok, k, params, 888000 + k)
        compare(rec, "e2e_extra rand_word", res, ref, k, params, N, n_tok, "extra")


def check_seed(q, E, rec, prompts, n=64):
    q.set_dflash_default(True)
    for nm in ("chat1", "code2"):
        ids = prompts[nm][0]
        kw = dict(temperature=0.9, top_k=40, top_p=0.95, seed=4242)
        a = list(map(int, E.generate_spec(ids, n, [], 3, **kw)))
        b = list(map(int, E.generate_spec(ids, n, [], 3, **kw)))
        c = list(map(int, E.generate_spec(ids, n, [], 3, graph=False, **kw)))
        d = list(map(int, E.generate_spec(ids, n, [], 3, **dict(kw, seed=4243))))
        rec(f"seed {nm}: DFlash k=3 same seed twice identical ({n} tokens)", a == b)
        rec(f"seed {nm}: DFlash k=3 graph == eager", a == c)
        rec(f"seed {nm}: DFlash k=3 different seed differs", a != d)
        h = list(map(int, E.generate_spec(ids, n, [], 3, temperature=0.0, top_k=20, seed=1)))
        ref = list(map(int, E.generate_fast(ids, n, [])))
        rec(f"seed {nm}: temperature 0 (DFlash greedy) == generate_fast ({n} tokens)", h == ref)
        q.set_dflash_default(False)
        z1 = list(map(int, E.generate_spec(ids, n, [], 3, **kw)))
        z2 = list(map(int, E.generate_spec(ids, n, [], 3, **kw)))
        rec(f"seed {nm}: MTP sampled same seed twice identical", z1 == z2)
        q.set_dflash_default(True)


def run_greedy(q, E, prompts, ks, n, dvs, df):
    q.set_dflash_default(df)
    out = {}
    for nm, (ids, _k) in prompts.items():
        for k in ks:
            for dv in dvs:
                out[f"{nm}|K{k}|dv{dv}"] = [int(x) for x in E.generate_spec(ids, n, STOP, k, draft_vocab=dv)]
        out[f"{nm}|fast"] = E.generate_fast(ids, n, STOP)
    return out


def check_speed(q, eng, rec, prompts, reps, ks, n=256, dv=65536, params=None):
    params = params or dict(temperature=1.0, top_p=0.95, top_k=20)
    res = []

    def one(ids, k, df, seed):
        q.set_dflash_default(df)
        out = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, True, True, n, STOP, 1024, params["temperature"], params["top_k"],
                                                 params["top_p"], 0.0, 1.0, 0.0, 0.0, seed, dv)]
        st = eng.spec_stats()
        toks = len(out) - 1
        return dict(tok_s=toks / st["ms_cycles"] * 1000.0 if st["ms_cycles"] else 0.0, tok_per_cycle=st["tok_per_cycle"], alpha1=st["alpha1"], alpha2=st["alpha2"],
                    alpha3=st["alpha3"], ms_per_cycle=st["ms_cycles"] / max(st["cycles"], 1), completion=len(out))

    first = next(iter(prompts.values()))[0]
    for df in (True, False):
        for k in sorted(set(ks)):
            one(first, k if df else 0, df, 1)
    for nm, (ids, kind) in prompts.items():
        arms = [(f"DFlash k={k}", True, k) for k in ks] + [("MTP auto", False, 0), ("MTP K=2", False, 2)]
        row = {}
        for tag, df, k in arms:
            rr = [one(ids, k, df, 100 + r) for r in range(reps)]
            med = lambda key: float(np.median([x[key] for x in rr]))  # noqa: E731
            row[tag] = {key: med(key) for key in rr[0]}
            row[tag]["runs"] = [x["tok_s"] for x in rr]
            print(f"[{nm}] {tag}: {row[tag]['tok_s']:.1f} tok/s ({row[tag]['tok_per_cycle']:.2f} tok/cycle, a1 {row[tag]['alpha1']:.3f}, {row[tag]['ms_per_cycle']:.1f} ms)", flush=True)
        res.append(dict(prompt=nm, arms=row))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--n-synth", type=int, default=400000)
    ap.add_argument("--n-extra", type=int, default=3000)
    ap.add_argument("--n-tok", type=int, default=6)
    ap.add_argument("--e2e-only", default="")
    ap.add_argument("--max-seq", type=int, default=16384)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prompts", default="strata128,chat1,code2,strata8k")
    ap.add_argument("--k", default="2,3,4,5")
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--dv", type=int, default=65536)
    ap.add_argument("--greedy-out", default="")
    ap.add_argument("--df", type=int, default=1)
    a = ap.parse_args()
    modes = a.mode.split(",")
    rec = Rec()
    t0 = time.time()
    extra = {}
    if modes == ["synth"]:
        import _dgxi_q4m  # noqa: F401  (the seam needs no engine, only the module and a CUDA context)
        check_synth(rec, a.n_synth)
        import _dgxi_q4m as _q
        if hasattr(_q, "sampler_counts"):  # K2: no synthetic lane may fall back to the single-block sampler
            _c = [int(x) for x in _q.sampler_counts()]
            rec("K2 sampler lanes: no fallback in the df synth seam", _c[1] == 0, chain=_c[0], fallback=_c[1])
    else:
        q, eng = mk(a)
        E = Eng(eng)
        if "synth" in modes:
            check_synth(rec, a.n_synth)
        prompts = build_prompts(a.model, sorted(set(["chat1", "code2"] + a.prompts.split(","))))
        if "seed" in modes:
            check_seed(q, E, rec, prompts)
        if "e2e" in modes:
            only = {int(x) for x in a.e2e_only.split(",") if x} or None
            check_e2e(q, E, rec, prompts, a.n, a.n_tok, only)
        if "extra" in modes:
            check_extra(q, E, rec, a.model, a.n_extra)
        if "greedy" in modes:
            pr = {k: prompts[k] for k in a.prompts.split(",") if k in prompts}
            toks = run_greedy(q, E, pr, [int(x) for x in a.k.split(",")], 160, [a.dv], bool(a.df))
            extra["greedy"] = toks
            if a.greedy_out:
                json.dump(toks, open(a.greedy_out, "w"))
            print("greedy dump:", len(toks), "sequences", flush=True)
        if "speed" in modes:
            pr = {k: prompts[k] for k in a.prompts.split(",") if k in prompts}
            extra["speed"] = check_speed(q, eng, rec, pr, a.reps, [int(x) for x in a.k.split(",")], dv=a.dv)
    holm = rec.holm()
    for fam, h in holm.items():
        print(f"HOLM {fam}: m={h['m']} smallest p={h['smallest_p']:.3g} threshold={h['holm_threshold_smallest']:.3g} rejected={len(h['rejected'])} tv_failures={len(h['tv_failures'])} "
              f"-> {'PASS' if h['passed'] else 'FAIL'}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(rows=rec.rows, holm=holm, **extra), open(a.out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    bad = [r for r in rec.rows if not r["ok"]] + [h for h in holm.values() if not h["passed"]]
    print(f"==== {len(rec.rows)} rows, {len(bad)} failures in {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
