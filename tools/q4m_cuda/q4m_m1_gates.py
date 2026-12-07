#!/usr/bin/env python3
"""M1 gates (docs/qwen4_dflash_plan.md section 7, docs/qwen4_results.md "M1"): MTP drafts sampled from q, accepted with min(1, p / q), residual max(p - q, 0).
Limits are those of Q5 (G5 accept_dist, G6 e2e_dist): chi-square p > 1e-3, total-variation limits 4 / sqrt(N) (pairs scaled by the sampling-noise floor),
written before the first measurement and never changed.

  synth    the PRODUCTION kernels (draft_sample, sample_rows, accept) on synthetic rows through Engine.spec_m1_test: first-token marginal, token-pair joint and
           the first-cycle accepted-count distribution against the exact closed forms, for K = 1 .. 7, q = p (acceptance 1), q random (a deliberately bad
           drafter), q with disjoint support (acceptance 0), a draft vocabulary smaller than the vocabulary, a permuted (ordered) draft vocabulary, and the
           temperature / top_k / top_p / min_p variants (q and p processed alike).
  e2e      first tokens of N sampled generations: speculative (M1 on, K = 1 .. 7 and auto) against non-speculative samp_token, two-sample chi-square p > 1e-3,
           at several temperature / top_p / top_k / min_p settings, plus the all-parameters prompt (penalties).
  seed     same seed -> same output with M1 on (graph and eager), different seed differs, temperature 0 == generate_fast (greedy untouched).
  greedy   greedy generate_spec token dump (the build under test); `compare A.json B.json` diffs two dumps (bitwise gate against the main build).
  sbench   sampled tok/s and tokens per cycle with M1 on / off (same build, alternating), recipe sampling parameters (T = 1, top_p 0.95, top_k 20).
usage: q4m_m1_gates.py --model /model --out FILE --mode synth,e2e,seed,greedy,sbench [--n 3000]"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "eval", "spec"))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import samp_checks as sc  # noqa: E402

V_FULL = 248320
STOP = [248046, 248044]


class Rec:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, **kw):
        self.rows.append(dict(name=name, ok=bool(ok), **{k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, np.integer) else v)) for k, v in kw.items()}))
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps({k: v for k, v in kw.items() if isinstance(v, (int, float))})[:260], flush=True)


# ------------------------------------------------------------------------------------------------ synth
def bf16(x):
    return sc.bf16_round(np.asarray(x, dtype=np.float32))


def rows_of(rng, n, V, kind):
    """n logit rows of kind: 'normal' (scales 0.5 .. 4), 'peaked' (one planted peak), 'flat', 'sparse' (most entries -inf)."""
    out = []
    for i in range(n):
        if kind == "flat":
            x = rng.standard_normal(V) * 0.05
        elif kind == "peaked":
            x = rng.standard_normal(V) * 0.7
            x[rng.integers(0, V)] += rng.uniform(6, 10)
        elif kind == "sparse":
            x = rng.standard_normal(V) * 1.5
            x[rng.random(V) < 0.7] = -np.inf
            if not np.isfinite(x).any():
                x[0] = 0.0
        else:
            x = rng.standard_normal(V) * [0.5, 1.0, 2.0, 4.0][i % 4]
            for j in rng.choice(V, int(rng.integers(0, 4)), replace=False):
                x[j] += rng.uniform(3, 8)
        out.append(x.astype(np.float32))
    return np.stack(out)


def proc(vals, P):
    p, amb = sc.vllm_port(vals.astype(np.float32), np.zeros(vals.shape[0], dtype=np.int64), np.zeros(vals.shape[0], dtype=bool), P)
    return p, bool(amb.any())


def run_synth_case(eng, rec, name, K, V, nd, plog, qlog, P, N, seed, perm=None):
    """plog [L][V], qlog [L][nd] float32 (any); the drafter's position i is token perm[i] (identity when None)."""
    L = K + 2
    if os.environ.get("M1_ONLY", "") not in name:
        return True
    pb, pv = bf16(plog[:L])
    qb, qv = bf16(qlog[:L])
    pp, qq = [], []
    amb = False
    for r in range(L):
        p, a1 = proc(pv[r], P)
        q, a2 = proc(qv[r], P)
        amb |= a1 or a2
        qt = np.zeros(V)
        qt[perm if perm is not None else np.arange(nd)] = q
        pp.append(p)
        qq.append(qt)
    pp, qq = np.array(pp), np.array(qq)
    mp = np.ascontiguousarray(perm.astype(np.int32)) if perm is not None else np.zeros(0, dtype=np.int32)
    o = eng.spec_m1_test(np.ascontiguousarray(pb.astype(np.uint16)), np.ascontiguousarray(qb.astype(np.uint16)), mp, int(K), int(N),
                         temperature=P.get("temperature", 1.0), top_k=P.get("top_k", 0), top_p=P.get("top_p", 1.0), min_p=P.get("min_p", 0.0), seed=int(seed))
    h1, h2, hc = o["h1"].astype(np.float64), o["h2"].astype(np.float64), o["hc"].astype(np.float64)[:K + 1]
    n = int(h1.sum())
    assert int(h2.sum()) == n and int(hc.sum()) == n, (h1.sum(), h2.sum(), hc.sum())
    s1, d1, pv1 = sc.chi2_gof(h1, pp[0])
    tv1 = 0.5 * np.abs(h1 / n - pp[0]).sum()
    pair = np.outer(pp[0], pp[1])
    s2, d2, pv2 = sc.chi2_gof(h2, pair)
    tv2 = 0.5 * np.abs(h2 / n - pair).sum()
    lim1 = 4.0 / math.sqrt(n)
    lim2 = 4.0 / math.sqrt(n) * max(1.0, float(np.sqrt(pair).sum()) / 5.0)
    al = np.array([np.minimum(pp[r], qq[r]).sum() for r in range(K)])
    cum = np.concatenate([[1.0], np.cumprod(al)])
    pc = np.array([cum[j] * (1 - al[j]) if j < K else cum[K] for j in range(K + 1)])
    sc_, dc, pvc = sc.chi2_gof(hc, pc)
    tvc = 0.5 * np.abs(hc / n - pc).sum()
    if float(al.min()) > 1 - 1e-9:  # q == p: acceptance is 1 up to float rounding of the two normalisers (a rejection needs u > 1 - 1e-7): the count cell is checked as tv <= 1e-5
        pvc = 1.0
        tvc_lim = 1e-5
    else:
        tvc_lim = lim1
    ok = pv1 > 1e-3 and tv1 <= lim1 and pv2 > 1e-3 and tv2 <= lim2 and pvc > 1e-3 and tvc <= tvc_lim
    rec(f"synth {name} K={K} (N={n})", ok, p_first=pv1, tv_first=tv1, lim_first=lim1, p_pair=pv2, tv_pair=tv2, lim_pair=lim2, p_count=pvc, tv_count=tvc,
        alpha1=al[0], mean_c=float((hc * (np.arange(K + 1) + 1)).sum() / n), exact_mean_c=float((pc * (np.arange(K + 1) + 1)).sum()), ambiguous=int(amb))
    return ok


def check_synth(eng, rec, N):
    rng = np.random.default_rng(20261206)
    V = 50
    seed = [int(os.environ.get("M1_SEED0", "7000"))]

    def nxt():
        seed[0] += 1
        return seed[0]

    for K in (1, 2, 3, 4, 5, 6, 7):  # q random (deliberately bad), plain temperature 1
        L = K + 2
        run_synth_case(eng, rec, "q random, T=1", K, V, V, rows_of(rng, L, V, "normal"), rows_of(rng, L, V, "normal"), dict(temperature=1.0), N, nxt())
    for K in (1, 2, 3, 7):  # q == p: acceptance 1
        L = K + 2
        pl = rows_of(rng, L, V, "normal")
        run_synth_case(eng, rec, "q == p", K, V, V, pl, pl.copy(), dict(temperature=1.0), N, nxt())
    for K in (1, 3):  # disjoint supports: acceptance 0
        L = K + 2
        pl = rows_of(rng, L, V, "normal")
        pl[:, 25:] = -np.inf
        ql = rows_of(rng, L, V, "normal")
        ql[:, :25] = -np.inf
        run_synth_case(eng, rec, "q disjoint from p", K, V, V, pl, ql, dict(temperature=1.0), N, nxt())
    for K in (1, 2, 4):  # peaked q, flat p and the reverse
        L = K + 2
        run_synth_case(eng, rec, "q peaked, p flat", K, V, V, rows_of(rng, L, V, "flat"), rows_of(rng, L, V, "peaked"), dict(temperature=1.0), N, nxt())
        run_synth_case(eng, rec, "q flat, p peaked", K, V, V, rows_of(rng, L, V, "peaked"), rows_of(rng, L, V, "flat"), dict(temperature=1.0), N, nxt())
    for K in (2, 3):  # sparse p and q (many -inf)
        L = K + 2
        run_synth_case(eng, rec, "sparse p and q", K, V, V, rows_of(rng, L, V, "sparse"), rows_of(rng, L, V, "sparse"), dict(temperature=1.0), N, nxt())
    for K in (1, 3):  # draft vocabulary smaller than the vocabulary (positions 0 .. nd - 1 = tokens 0 .. nd - 1)
        L = K + 2
        nd = 20
        run_synth_case(eng, rec, f"draft vocabulary {nd} of {V} (identity)", K, V, nd, rows_of(rng, L, V, "normal"), rows_of(rng, L, nd, "normal"), dict(temperature=1.0), N, nxt())
    for K in (1, 2, 4):  # an ordered (permuted) draft vocabulary of 30 tokens
        L = K + 2
        nd = 30
        perm = rng.permutation(V)[:nd]
        run_synth_case(eng, rec, f"draft vocabulary {nd} of {V} (permuted order)", K, V, nd, rows_of(rng, L, V, "normal"), rows_of(rng, L, nd, "normal"), dict(temperature=1.0), N,
                       nxt(), perm=perm)
    params = [dict(temperature=0.7), dict(temperature=1.3, top_k=10), dict(temperature=1.0, top_p=0.9), dict(temperature=0.8, top_k=20, top_p=0.95),
              dict(temperature=1.0, min_p=0.05), dict(temperature=0.6, top_k=5, min_p=0.1), dict(temperature=1.0, top_p=0.95, top_k=20),
              dict(temperature=2.0, top_p=0.5), dict(temperature=1.0, top_k=1)]
    for P in params:
        for K in (1, 3):
            for tries in range(30):  # redraw rows whose keep decision sits within float noise of a threshold (the numpy port and the device may legitimately differ there)
                L = K + 2
                pl, ql = rows_of(rng, L, V, "normal"), rows_of(rng, L, V, "normal")
                pv, qv = bf16(pl)[1], bf16(ql)[1]
                if not any(proc(pv[r], P)[1] or proc(qv[r], P)[1] for r in range(L)):
                    break
            run_synth_case(eng, rec, f"q random, {P}", K, V, V, pl, ql, P, N, nxt())
    for P in (dict(temperature=0.8, top_k=20, top_p=0.95), dict(temperature=1.0, top_p=0.9)):  # processed q over a draft vocabulary, permuted
        K, L, nd = 3, 5, 30
        perm = rng.permutation(V)[:nd]
        run_synth_case(eng, rec, f"draft vocabulary 30 permuted, {P}", K, V, nd, rows_of(rng, L, V, "normal"), rows_of(rng, L, nd, "normal"), P, N, nxt(), perm=perm)


# ------------------------------------------------------------------------------------------------ engine-level
class Eng:
    def __init__(self, eng):
        self.e = eng

    def _prefill(self, ids):
        e = self.e
        e.reset()
        e.mtp_reset()
        h = None
        for c0 in range(0, len(ids), 1024):
            h, _ = e.prefill(np.array(ids[c0:c0 + 1024], dtype=np.int64), -1, 1024, 1)
        return h

    def generate_fast(self, ids, n, stop):
        h = self._prefill(ids)
        t0 = int(self.e.argmax_logits(h[-1:])[0])
        self.e.fast_begin(False)
        out = [t0] + [int(x) for x in self.e.fast_generate(t0, n - 1, True)] if n > 1 else [t0]
        for i, t in enumerate(out):
            if t in stop:
                return out[:i + 1]
        return out

    def generate_spec(self, ids, n, stop, k, graph=True, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0,
                      frequency_penalty=0.0, seed=0, draft_vocab=65536):
        return self.e.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, graph, graph, n, list(stop), 1024, temperature, top_k, top_p, min_p,
                                    repetition_penalty, presence_penalty, frequency_penalty, seed, draft_vocab)

    def generate_sampled(self, ids, n, stop, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0,
                         frequency_penalty=0.0, seed=0, **_):
        e = self.e
        ids = [int(x) for x in ids]
        T = len(ids)
        h = self._prefill(ids)
        e.samp_setup(np.array(ids, dtype=np.int64), temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty, frequency_penalty, seed)
        tok = int(e.samp_token(e.logits(h[-1:]).reshape(-1), T - 1))
        out = [tok]
        e.fast_begin(False)
        i = 0
        while len(out) < n and tok not in stop:
            _, lg = e.fast_step(tok, True, True)
            tok = int(e.samp_token(np.asarray(lg).reshape(-1), T + i))
            out.append(tok)
            i += 1
        return out


def gen_arm(E, ids, arm, N, n_tok, k, params, seed0):
    res = np.zeros((N, n_tok), dtype=np.int64)
    for i in range(N):
        if arm == "spec":
            o = E.generate_spec(ids, n_tok, [], k, seed=seed0 + i, **params)
        else:
            o = E.generate_sampled(ids, n_tok, [], seed=seed0 + 1000003 + i, **params)  # independent seeds: the arms are independent samples
        res[i, :len(o)] = o[:n_tok]
    return res


def compare_arms(rec, tag, a, b, k, params, N, n_tok):
    out = True
    for j in range(n_tok):
        ha, hb = np.bincount(a[:, j], minlength=V_FULL), np.bincount(b[:, j], minlength=V_FULL)
        stat, dof, pv = sc.chi2_two_sample(ha, hb)
        ok = pv > 1e-3
        out &= ok
        rec(f"{tag} token {j}: spec M1 K={'auto' if k <= 0 else k} vs non-spec (N={N}, {params})", ok, chi2=stat, dof=dof, pvalue=pv, support=int((ha > 0).sum()))
    pa, pb = a[:, 0] * V_FULL + a[:, 1], b[:, 0] * V_FULL + b[:, 1]
    u = np.unique(np.concatenate([pa, pb]))
    ha = np.array([(pa == x).sum() for x in u])
    hb = np.array([(pb == x).sum() for x in u])
    stat, dof, pv = sc.chi2_two_sample(ha, hb)
    ok = pv > 1e-3
    rec(f"{tag} pair (tokens 0,1): spec M1 K={'auto' if k <= 0 else k} vs non-spec (N={N})", ok, chi2=stat, dof=dof, pvalue=pv, cells=len(u))
    return out & ok


E2E_PLAN = [
    # (prompt, params, [K ...])
    ("chat1", dict(temperature=1.0, top_k=20), [1, 2, 3, 5, 7, 0]),
    ("code2", dict(temperature=1.0, top_k=20), [2, 7, 0]),
    ("chat1", dict(temperature=0.7, top_p=0.9), [2]),
    ("code2", dict(temperature=1.3, top_k=50, min_p=0.02), [3]),
    ("chat1", dict(temperature=1.0, top_p=0.95, top_k=20), [0]),
]


def check_e2e(E, rec, prompts, N, n_tok, only=None):
    import _dgxi_q4m as q
    q.set_q_draft_default(True)
    base = {}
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
            print(f"  [{pname} {params}] spec K={k} {N} gens {time.time() - t0:.0f}s (total {time.time() - t_all:.0f}s)", flush=True)
            compare_arms(rec, f"e2e {pname}", res, ref, k, params, N, n_tok)


def check_extra(E, rec, model, N, n_tok=6):
    from server.model_select import make_tok, make_template
    tok = make_tok(model)
    tpl = make_template(model, tok)
    ids = [int(x) for x in tpl.prompt_ids([{"role": "user", "content": "Pick one random English word and reply with only that word."}], enable_thinking=False)]
    params = dict(temperature=1.3, top_k=0, top_p=0.95, min_p=0.01, presence_penalty=0.8, frequency_penalty=0.8, repetition_penalty=1.1)
    ref = gen_arm(E, ids, "non", N, n_tok, 0, params, 777)
    for k in (3, 0):
        res = gen_arm(E, ids, "spec", N, n_tok, k, params, 888000 + k)
        compare_arms(rec, "e2e_extra rand_word", res, ref, k, params, N, n_tok)


def check_seed(E, rec, prompts, n=64):
    import _dgxi_q4m as q
    q.set_q_draft_default(True)
    for nm in ("chat1", "code2"):
        ids = prompts[nm][0]
        kw = dict(temperature=0.9, top_k=40, top_p=0.95, seed=4242)
        a = list(map(int, E.generate_spec(ids, n, [], 3, **kw)))
        b = list(map(int, E.generate_spec(ids, n, [], 3, **kw)))
        c = list(map(int, E.generate_spec(ids, n, [], 3, graph=False, **kw)))
        d = list(map(int, E.generate_spec(ids, n, [], 3, **dict(kw, seed=4243))))
        rec(f"seed {nm}: M1 K=3 same seed twice identical ({n} tokens)", a == b)
        rec(f"seed {nm}: M1 K=3 graph == eager", a == c)
        rec(f"seed {nm}: M1 K=3 different seed differs", a != d)
        a2 = list(map(int, E.generate_spec(ids, n, [], 0, **kw)))
        a3 = list(map(int, E.generate_spec(ids, n, [], 0, **kw)))
        rec(f"seed {nm}: M1 auto-K same seed twice identical", a2 == a3)
        h = list(map(int, E.generate_spec(ids, n, [], 3, temperature=0.0, top_k=20, seed=1)))
        ref = list(map(int, E.generate_fast(ids, n, [])))
        rec(f"seed {nm}: temperature 0 == generate_fast ({n} tokens)", h == ref)
        q.set_q_draft_default(False)
        z1 = list(map(int, E.generate_spec(ids, n, [], 3, **kw)))
        z2 = list(map(int, E.generate_spec(ids, n, [], 3, **kw)))
        rec(f"seed {nm}: M1 off (legacy drafts) same seed twice identical", z1 == z2)
        q.set_q_draft_default(True)


def run_greedy(E, prompts, ks, n, dvs):
    out = {}
    for nm, (ids, _k) in prompts.items():
        for k in ks:
            for dv in dvs:
                t = [int(x) for x in E.generate_spec(ids, n, STOP, k, draft_vocab=dv)]
                out[f"{nm}|K{k}|dv{dv}"] = t
        out[f"{nm}|fast"] = E.generate_fast(ids, n, STOP)
    return out


SAMP_SETTINGS = [dict(temperature=1.0, top_k=20, top_p=0.95), dict(temperature=0.7, top_p=0.9), dict(temperature=1.3, top_k=50, min_p=0.02),
                 dict(temperature=0.9, top_k=40, repetition_penalty=1.1, presence_penalty=0.5, frequency_penalty=0.3), dict(temperature=0.0, top_k=20, repetition_penalty=1.1)]


def run_sampdump(E, prompts, ks, n, dv):
    """M1.R check: sampled generate_spec token dump for a few prompts x settings x K x seeds (M1 NOT touched: the build's own default). Two dumps
    (main build, current build) are diffed with --compare."""
    out = {}
    for nm, (ids, _k) in prompts.items():
        for si, st in enumerate(SAMP_SETTINGS):
            for k in ks:
                for seed in (11, 12):
                    out[f"{nm}|S{si}|K{k}|seed{seed}"] = [int(x) for x in E.generate_spec(ids, n, STOP, k, seed=seed, draft_vocab=dv, **st)]
    return out


def check_sbench(eng, rec, prompts, reps, ks, n=256):
    import _dgxi_q4m as q
    res = []
    params = dict(temperature=1.0, top_p=0.95, top_k=20)
    first = next(iter(prompts.values()))[0]
    for on in (True, False):  # warm-up of both graph variants
        q.set_q_draft_default(on)
        for k in sorted(set(ks)):
            eng.spec_generate(np.array(first, dtype=np.int64), k, 0.0, True, True, 64, STOP, 1024, 1.0, 20, 0.95, 0.0, 1.0, 0.0, 0.0, 1, 32768)
    for nm, (ids, kind) in prompts.items():
        for k in ks:
            row = {}
            for on in (True, False):
                q.set_q_draft_default(on)
                rr = []
                for r in range(reps):
                    out = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, True, True, n, STOP, 1024, params["temperature"], params["top_k"],
                                                             params["top_p"], 0.0, 1.0, 0.0, 0.0, 100 + r, 32768)]
                    st = eng.spec_stats()
                    toks = len(out) - 1
                    rr.append(dict(tok_s=toks / st["ms_cycles"] * 1000.0 if st["ms_cycles"] else 0.0, tok_per_cycle=st["tok_per_cycle"], alpha1=st["alpha1"],
                                   alpha2=st["alpha2"], alpha3=st["alpha3"], ms_per_cycle=st["ms_cycles"] / max(st["cycles"], 1), rows=st["rows"] / max(st["cycles"], 1),
                                   completion=len(out)))
                med = lambda key: float(np.median([x[key] for x in rr]))  # noqa: E731
                row["on" if on else "off"] = {key: med(key) for key in rr[0]}
                row["on" if on else "off"]["runs"] = [x["tok_s"] for x in rr]
            res.append(dict(prompt=nm, k=k, **row))
            print(f"[{nm}] K={'auto' if k <= 0 else k}: M1 on {row['on']['tok_s']:.1f} tok/s ({row['on']['tok_per_cycle']:.2f} tok/cycle, a1 {row['on']['alpha1']:.3f}, "
                  f"{row['on']['ms_per_cycle']:.1f} ms) | off {row['off']['tok_s']:.1f} ({row['off']['tok_per_cycle']:.2f}, a1 {row['off']['alpha1']:.3f}, "
                  f"{row['off']['ms_per_cycle']:.1f} ms) | x{row['on']['tok_s'] / max(row['off']['tok_s'], 1e-9):.3f}", flush=True)
    q.set_q_draft_default(True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", default="")
    ap.add_argument("--mode", default="synth")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--n-synth", type=int, default=400000)
    ap.add_argument("--n-extra", type=int, default=1500)
    ap.add_argument("--n-tok", type=int, default=5)
    ap.add_argument("--e2e-only", default="", help="comma list of E2E_PLAN indices")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prompts", default="strata128,chat1,code2,strata8k")
    ap.add_argument("--k", default="0,1,2")
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--dv", type=int, default=32768)
    ap.add_argument("--greedy-out", default="")
    ap.add_argument("--compare", nargs=2, default=None, help="diff two greedy dumps (CPU only)")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)
    import _dgxi_q4m as q
    from q4m_spec_bench import build_prompts
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    if a.dv_order:
        print("draft order:", eng.set_draft_order(a.dv_order), "ids", flush=True)
    print("q_draft_default", getattr(q, "q_draft_default", lambda: "n/a (main build)")(), flush=True)
    rec = Rec()
    E = Eng(eng)
    modes = a.mode.split(",")
    t0 = time.time()
    extra = {}
    if "synth" in modes:
        check_synth(eng, rec, a.n_synth)
        if hasattr(q, "sampler_counts"):  # K2: no synthetic lane may fall back to the single-block sampler
            c = [int(x) for x in q.sampler_counts()]
            rec("K2 sampler lanes: no fallback in the synth seam", c[1] == 0, chain=c[0], fallback=c[1])
    if any(m in modes for m in ("e2e", "seed", "greedy", "sbench", "sampdump")):
        prompts = build_prompts(a.model, sorted(set(["chat1", "code2"] + a.prompts.split(","))))
    if "seed" in modes:
        check_seed(E, rec, prompts)
    if "e2e" in modes:
        only = {int(x) for x in a.e2e_only.split(",") if x} or None
        check_e2e(E, rec, prompts, a.n, a.n_tok, only)
    if "extra" in modes:
        check_extra(E, rec, a.model, a.n_extra)
    if "greedy" in modes:
        pr = {k: prompts[k] for k in a.prompts.split(",") if k in prompts}
        toks = run_greedy(E, pr, [int(x) for x in a.k.split(",")], 160, [a.dv])
        extra["greedy"] = toks
        if a.greedy_out:
            json.dump(toks, open(a.greedy_out, "w"))
        print("greedy dump:", len(toks), "sequences", flush=True)
    if "sampdump" in modes:
        pr = {k: prompts[k] for k in a.prompts.split(",") if k in prompts}
        toks = run_sampdump(E, pr, [int(x) for x in a.k.split(",")], 96, a.dv)
        extra["greedy"] = toks
        if a.greedy_out:
            json.dump(toks, open(a.greedy_out, "w"))
        print("sampled dump:", len(toks), "sequences", flush=True)
    if "sbench" in modes:
        pr = {k: prompts[k] for k in a.prompts.split(",") if k in prompts}
        extra["sbench"] = check_sbench(eng, rec, pr, a.reps, [int(x) for x in a.k.split(",")])
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(rows=rec.rows, **extra), open(a.out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    bad = [r for r in rec.rows if not r["ok"]]
    print(f"==== {len(rec.rows) - len(bad)}/{len(rec.rows)} passed in {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if bad else 0)


def compare(files):
    a, b = (json.load(open(f)) for f in files[:2])
    a, b = a.get("greedy", a), b.get("greedy", b)
    bad = [k for k in a if a[k] != b.get(k)]
    print(f"greedy dumps: {len(a) - len(bad)}/{len(a)} identical (keys only in one: {len(set(a) ^ set(b))})", flush=True)
    for k in bad[:10]:
        print("DIFF", k)
    sys.exit(1 if bad or set(a) != set(b) else 0)


if __name__ == "__main__":
    main()
