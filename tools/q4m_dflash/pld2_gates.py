#!/usr/bin/env python3
"""PLD2 gates (docs/qwen4_pld2_plan.md, stages P2.2 / P2.3): prompt-lookup drafting inside the MTP solo cycle for SAMPLED requests. Engine module _dgxi_q4m, inside a GPU window.
Limits are written here before the first measurement and are not changed afterwards: Holm alpha = 0.01 per family, chi-square floor p > 1e-3 for the end-to-end arms,
total variation <= 4 / sqrt(N), N = 400,000 trials per synthetic case.

  synth   P2.2: the production decision kernels (spec_decide / cdf_pick / Philox, Engine.pld_mtp_test) with a per-cycle choice between a deterministic "MTP" proposal and a "PLD"
          proposal. Positive controls P1 (history choice, M1 off), P2 (agreement rule with argmax MTP drafts), P3 (history choice, M1 on, PLD rows one-hot) must PASS;
          negative controls N1 (agreement with a q-drawn draft), N2 (PLD rows verified with a stale q), N3 (cycle 2 is PLD iff its own verifier uniform < 0.5),
          N4 (PLD width peeks at the acceptance uniforms) must FAIL (Holm rejection in at least one case). Statistics: first token, token pair, token pair (1, 2) and the first
          token of a cycle split by its source and start position (the statistic that sees the choice) against the exact law (the target rows do not depend on the prefix).
  e2e     P2.3: PLD2 on (MTP drafter, M1 off) against non-speculative sampling (samp_token on the T = 1 fast logits), N per arm, disjoint seed ranges, tokens 0..n_tok-1 and pairs
          (t, t + 1), two-sample chi-square p > 1e-3 with Holm alpha = 0.01 per arm family; counts of PLD cycles / transitions per arm (an arm where PLD never fired proves nothing).
  seed    same seed twice identical, graph == eager, different seeds differ (PLD2 on); greedy-with-penalties bitwise equal to non-speculative and to PLD2 off.
  nohit   sampled generate_spec with PLD2 on / off on prompts / settings (90 runs): bitwise identical whenever no PLD cycle ran.
usage: pld2_gates.py --mode synth,e2e,seed,nohit --out FILE [--n 3000]"""
import argparse
import collections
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
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_cuda"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
import samp_checks as sc  # noqa: E402

ALPHA = 0.01
V_FULL = 248320
STOP = [248046, 248044]
L = 10


class Rec:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, **kw):
        self.rows.append(dict(name=name, ok=bool(ok), **{k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, np.integer) else v)) for k, v in kw.items()}))
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps({k: v for k, v in kw.items() if isinstance(v, (int, float))})[:300], flush=True)


def holm(ps, alpha=ALPHA):
    """ps: list of (p, label). Returns the Holm step-down rejections."""
    ps = sorted(ps, key=lambda x: x[0])
    m = len(ps)
    rej = []
    for i, (p, lab) in enumerate(ps):
        if p <= alpha / (m - i):
            rej.append((p, lab))
        else:
            break
    return rej, (ps[0] if ps else None), m


# ------------------------------------------------------------------------------------------------ P2.2 synthetic seam
RULES = {  # id: (name, expected)
    "P0": (0, "pass"), "P1": (1, "pass"), "P2": (2, "pass"), "P3": (7, "pass"),
    "N1": (3, "fail"), "N2": (4, "fail"), "N3": (5, "fail"), "N4": (6, "fail"),
}


def make_rows(rng, V, kind):
    out = []
    for i in range(L):
        if kind == "flat":
            x = rng.standard_normal(V) * 0.3
        elif kind == "peaked":
            x = rng.standard_normal(V) * 0.7
            x[rng.integers(0, V)] += rng.uniform(3, 6)
        elif kind == "topk":  # top_k-masked (8 survivors), the Claude Code setting in miniature
            x = rng.standard_normal(V) * 1.2
            keep = np.argsort(-x)[:8]
            m = np.full(V, -np.inf)
            m[keep] = x[keep]
            x = m
        else:
            x = rng.standard_normal(V) * 1.2
        e = np.exp(x - x.max())
        out.append((e / e.sum()).astype(np.float32))
    return np.stack(out)


def make_tables(rng, V, p, q):
    nt = V * L
    dM = rng.integers(0, V, size=(nt, 8)).astype(np.int32)
    dP = rng.integers(0, V, size=(nt, 8)).astype(np.int32)
    for idx in range(nt):
        s = idx % L
        for r in range(8):
            rr = min(s + r, L - 1)
            if rng.random() < 0.55:
                dM[idx, r] = int(np.argmax(p[rr]))
            u = rng.random()
            if u < 0.35:
                dP[idx, r] = int(np.argmax(p[rr]))
            elif u < 0.6:
                dP[idx, r] = dM[idx, r]
            elif r == 0 and u < 0.8:
                dP[idx, r] = int(np.argmax(q[min(s, L - 1)]))
    mP = rng.integers(1, 8, size=nt).astype(np.int32)
    nM = rng.integers(1, 4, size=nt).astype(np.int32)
    return dM.reshape(-1), dP.reshape(-1), mP, nM


def synth_case(eng, rule_name, V, kind, seed, N):
    rule = RULES[rule_name][0]
    rng = np.random.default_rng(seed)
    p = make_rows(rng, V, kind)
    qlog = rng.standard_normal((L, V)) * 2.0
    q = np.exp(qlog - qlog.max(1, keepdims=True))
    q = (q / q.sum(1, keepdims=True)).astype(np.float32)
    q = np.maximum(q, 1e-6)
    q = (q / q.sum(1, keepdims=True)).astype(np.float32)
    dM, dP, mP, nM = make_tables(rng, V, p, q)
    r = eng.pld_mtp_test(np.ascontiguousarray(p), np.ascontiguousarray(q), dM, dP, mP, nM, int(rule), int(N), int(7000 + 31 * seed + rule))
    h1, h2, h23, hf, hs = (np.asarray(r[k], dtype=np.float64) for k in ("h1", "h2", "h23", "hfirst", "hsrc"))
    p64 = p.astype(np.float64)
    p64 /= p64.sum(1, keepdims=True)
    tests = []
    tests.append(("first", sc.chi2_gof(h1, p64[0])[2]))
    tests.append(("pair01", sc.chi2_gof(h2, np.outer(p64[0], p64[1]))[2]))
    tests.append(("pair12", sc.chi2_gof(h23, np.outer(p64[1], p64[2]))[2]))
    hf = hf.reshape(3, 2, V)
    for c in range(3):
        for src in range(2):
            if hf[c, src].sum() >= 3000:
                tests.append((f"first[c{c},src{src}]", sc.chi2_gof(hf[c, src], p64[c])[2]))
    tv = 0.5 * np.abs(h1 / h1.sum() - p64[0]).sum()
    src_frac = [float(hs[2 * c + 1] / max(hs[2 * c] + hs[2 * c + 1], 1)) for c in range(3)]
    return dict(rule=rule_name, V=V, kind=kind, seed=seed, N=N, tests=tests, tv=float(tv), tv_ok=bool(tv <= 4 / math.sqrt(N)), pld_frac_by_cycle=src_frac)


CASES = [(12, "peaked", 1), (16, "flat", 2), (24, "topk", 3), (32, "normal", 4), (10, "topk", 5), (20, "peaked", 6)]


def do_synth(eng, rec, N, off=0):
    out = {}
    for rn in ("P0", "P1", "P2", "P3", "N1", "N2", "N3", "N4"):
        exp = RULES[rn][1]
        ps, cases = [], []
        for (V, kind, seed) in CASES:
            c = synth_case(eng, rn, V, kind, seed + off, N)
            cases.append(c)
            for (lab, pv) in c["tests"]:
                ps.append((pv, f"V{V}/{kind}/{lab}"))
        rej, mn, m = holm(ps)
        tv_bad = [c for c in cases if not c["tv_ok"]]
        switched = all(0.02 < max(c["pld_frac_by_cycle"]) for c in cases) if rn != "P0" else True
        if exp == "pass":
            ok = (not rej) and not tv_bad and switched
        else:
            ok = bool(rej) or bool(tv_bad)  # the control must be detected
        out[rn] = dict(expected=exp, m=m, alpha=ALPHA, rejected=[(float(a), b) for a, b in rej[:8]], n_rejected=len(rej), smallest=(float(mn[0]), mn[1]) if mn else None,
                       tv_failures=len(tv_bad), switched=switched, pld_frac=[c["pld_frac_by_cycle"] for c in cases], N=N)
        rec(f"synth {rn} ({'must pass' if exp == 'pass' else 'must FAIL'}): m={m} tests, Holm alpha {ALPHA}, rejections {len(rej)}, smallest p {mn[0]:.3g} at {mn[1]}, "
            f"TV failures {len(tv_bad)}, source switched {switched}", ok, n_rejected=len(rej), smallest_p=float(mn[0]), m=m)
    return out


# ------------------------------------------------------------------------------------------------ P2.3 e2e
class Eng:
    def __init__(self, eng):
        self.e = eng

    def generate_spec(self, ids, n, stop, k, graph=True, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, seed=0,
                      draft_vocab=65536):
        return self.e.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, graph, graph, n, list(stop), 1024, temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty,
                                    frequency_penalty, seed, draft_vocab)

    def _prefill(self, ids):
        e = self.e
        e.reset()
        e.mtp_reset()
        h = None
        for c0 in range(0, len(ids), 1024):
            h, _ = e.prefill(np.array(ids[c0:c0 + 1024], dtype=np.int64), -1, 1024, 1)
        return h

    def generate_sampled(self, ids, n, stop, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, seed=0, **_):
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


def copy_prompt(model, kind, n_file=200, n_suffix=20):
    """kind 'copy' (T1 prompt: a file in the prompt + 'repeat it with X renamed' + the first n_suffix tokens of the file already written as the assistant's start, so the first cycle hits L >= 12)."""
    from server.model_select import make_tok, make_template
    tok = make_tok(model)
    tpl = make_template(model, tok)
    path = os.path.join(os.path.dirname(os.__file__), "textwrap.py")
    txt = open(path).read()
    ids = tok.encode(txt)
    body_txt = tok.decode(ids[:n_file])
    body = f"Here is a file:\n\n```\n{body_txt}\n```\n\nRepeat this file in full, with every occurrence of `wrap` renamed to `wrap_v2`. Output only the code."
    pids = [int(x) for x in tpl.prompt_ids([{"role": "user", "content": body}], enable_thinking=False)]
    # the assistant has already written a slice of the file that ends 2 tokens before the first occurrence of the renamed identifier (after token 40): the first cycle copies at T = 8, and the
    # rename (`wrap` -> `wrap_v2`) breaks the copy a few tokens later, so PLD -> MTP transitions occur inside the first 12 tokens
    fid = [int(x) for x in tok.encode(body_txt)]
    j = next((i for i in range(40, len(fid)) if "wrap" in tok.decode([fid[i]])), 60)
    start = [int(x) for x in tok.encode("```python\n")] + fid[max(0, j - 2 - n_suffix):j - 2]
    return pids + start


def rep_prompt(model):
    """An entropic prompt where PLD fires: the assistant has already written a list that repeats a 5-name cycle twice; whether the model keeps cycling or deviates is uncertain."""
    from server.model_select import make_tok, make_template
    tok = make_tok(model)
    tpl = make_template(model, tok)
    pids = [int(x) for x in tpl.prompt_ids([{"role": "user", "content": "Write a long list of random first names, separated by commas, no other text."}], enable_thinking=False)]
    start = [int(x) for x in tok.encode("Alice, Bob, Carol, Dave, Eve, Alice, Bob, Carol, Dave, Eve, Alice, Bob, Carol")]
    return pids + start


def pld_set(q, on_mtp, minlen=12, maxm=7, fp2=True):
    q.Engine.pld_set(False, int(minlen), int(maxm), True, bool(fp2), 1 if on_mtp else 0, int(minlen))  # minlen = the MTP threshold of these gates


def gen_arm(E, q, ids, arm, N, n_tok, params, seed0, minlen=12, fp2=True):
    res = np.zeros((N, n_tok), dtype=np.int64)
    pc = pt = pa = 0
    for i in range(N):
        if arm == "spec":
            pld_set(q, True, minlen, 7, fp2)
            o = E.generate_spec(ids, n_tok, [], 0, seed=seed0 + i, **params)
            st = E.e.spec_stats()
            pc += int(st.get("pld_cyc", 0))
            pt += int(st.get("pld_trans", 0))
            pa += int(st.get("pld_acc", 0))
        else:
            pld_set(q, False)
            o = E.generate_sampled(ids, n_tok, [], seed=seed0 + 1000003 + i, **params)
        res[i, :len(o)] = o[:n_tok]
    return res, dict(pld_cyc=pc, pld_trans=pt, pld_acc=pa)


def compare_arms(rec, tag, a, b, N, n_tok, extra):
    ps = []
    for j in range(n_tok):
        stat, dof, pv = sc.chi2_two_sample(np.bincount(a[:, j], minlength=V_FULL), np.bincount(b[:, j], minlength=V_FULL))
        ps.append((pv, f"token{j}"))
    for j in range(n_tok - 1):
        pa, pb = a[:, j] * V_FULL + a[:, j + 1], b[:, j] * V_FULL + b[:, j + 1]
        u = np.unique(np.concatenate([pa, pb]))
        ha = np.array([(pa == x).sum() for x in u])
        hb = np.array([(pb == x).sum() for x in u])
        stat, dof, pv = sc.chi2_two_sample(ha, hb)
        ps.append((pv, f"pair{j}"))
    rej, mn, m = holm(ps)
    ok = (not rej) and extra["pld_cyc"] > 0
    rec(f"e2e {tag}: N={N}, {m} tests, Holm alpha {ALPHA}, rejections {len(rej)}, smallest p {mn[0]:.3g} at {mn[1]}, min raw p>1e-3: {all(p > 1e-3 for p, _ in ps)}, "
        f"PLD cycles {extra['pld_cyc']} (acc {extra['pld_acc']}, PLD->MTP transitions {extra['pld_trans']})", ok and all(p > 1e-3 for p, _ in ps), smallest_p=float(mn[0]), n_rejected=len(rej),
        pld_cyc=extra["pld_cyc"], pld_trans=extra["pld_trans"], pld_acc=extra["pld_acc"])
    return ok


P_A = dict(temperature=1.0, top_k=20, top_p=0.95)
P_ALL = dict(temperature=1.3, top_k=0, top_p=0.95, min_p=0.01, presence_penalty=0.8, frequency_penalty=0.8, repetition_penalty=1.1)
P_C = dict(temperature=0.7, top_p=0.9)
P_REP = dict(temperature=1.3, top_k=50, top_p=0.95)
P_HOT = dict(temperature=1.5, top_k=50, top_p=1.0)
# (label, prompt, params, minlen, fp2, ref key)
E2E_PLAN = [
    ("copy_t1 minlen12", "copy", P_A, 12, True, "copy_A"),
    ("copy_t1 minlen3 fp2off", "copy", P_A, 3, False, "copy_A"),
    ("rep list T1.3 top_k50 minlen3", "rep", P_REP, 3, False, "rep_B"),  # replaces chat1 (no repeat in 12 tokens: PLD never fired there, the arm proved nothing)
    ("all-params copy minlen3", "copy", P_ALL, 3, False, "copy_ALL"),
    ("code2 T0.7 minlen12", "code2", P_C, 12, True, "code2_C"),
    ("copy hot (T1.5 top_k 50) minlen3 fp2off", "copy", P_HOT, 3, False, "copy_HOT"),  # extra, high entropy: PLD proposals are accepted partially, many transitions
]


def do_e2e(E, q, rec, model, N, n_tok, only, prompts):
    refs = {}
    t_all = time.time()
    for pi, (lab, pname, params, minlen, fp2, rk) in enumerate(E2E_PLAN):
        if only is not None and pi not in only:
            continue
        ids = prompts[pname]
        if rk not in refs:
            t0 = time.time()
            refs[rk] = gen_arm(E, q, ids, "non", N, n_tok, params, 5000 + 97 * pi)[0]
            print(f"  [{lab}] non-spec arm {N} gens {time.time() - t0:.0f}s", flush=True)
        t0 = time.time()
        res, extra = gen_arm(E, q, ids, "spec", N, n_tok, params, 90000 + 1000 * pi, minlen, fp2)
        print(f"  [{lab}] PLD2 arm {N} gens {time.time() - t0:.0f}s (total {time.time() - t_all:.0f}s) {extra}", flush=True)
        compare_arms(rec, lab, res, refs[rk], N, n_tok, extra)
    pld_set(q, False)


def do_seed(E, q, rec, prompts, n=64):
    for nm in ("copy", "chat1"):
        ids = prompts[nm]
        kw = dict(temperature=0.9, top_k=40, top_p=0.95, seed=4242)
        pld_set(q, True, 3, 7, False)
        a = list(map(int, E.generate_spec(ids, n, [], 0, **kw)))
        pa = int(E.e.spec_stats().get("pld_cyc", 0))
        b = list(map(int, E.generate_spec(ids, n, [], 0, **kw)))
        c = list(map(int, E.generate_spec(ids, n, [], 0, graph=False, **kw)))
        d = list(map(int, E.generate_spec(ids, n, [], 0, **dict(kw, seed=4243, temperature=1.5, top_k=0))))
        a_hot = list(map(int, E.generate_spec(ids, n, [], 0, **dict(kw, seed=4242, temperature=1.5, top_k=0))))
        rec(f"seed {nm}: PLD2 (minlen 3) same seed twice identical ({n} tokens, PLD cycles {pa})", a == b and pa > 0 or (nm == "chat1" and a == b))
        rec(f"seed {nm}: PLD2 graph == eager", a == c)
        rec(f"seed {nm}: PLD2 different seed differs (T 1.5, top_k 0; a copy of a file is deterministic at any seed, not required there)", a_hot != d or nm == "copy")
        # greedy with penalties: bitwise equal to non-speculative and to PLD2 off
        gp = dict(temperature=0.0, repetition_penalty=1.1)
        g_on = list(map(int, E.generate_spec(ids, n, [], 0, seed=1, **gp)))
        gpc = int(E.e.spec_stats().get("pld_cyc", 0))
        pld_set(q, False)
        g_off = list(map(int, E.generate_spec(ids, n, [], 0, seed=1, **gp)))
        g_ns = list(map(int, E.generate_sampled(ids, n, [], seed=1, **gp)))
        rec(f"seed {nm}: greedy + repetition 1.1, PLD2 minlen 3 == PLD2 off (PLD cycles {gpc})", g_on == g_off)
        rec(f"seed {nm}: greedy + repetition 1.1, PLD2 off == non-speculative", g_off == g_ns)
        pld_set(q, True, 3, 7, False)
        g3 = list(map(int, E.generate_spec(ids, n, [], 0, seed=1, **gp)))
        rec(f"seed {nm}: greedy + repetition 1.1, PLD2 on == non-speculative", g3 == g_ns)
    pld_set(q, False)


def do_nohit(E, q, rec, prompts, n=96):
    SETTINGS = [dict(temperature=1.0, top_k=20, top_p=0.95), dict(temperature=0.7, top_p=0.9), dict(temperature=1.3, top_k=50, min_p=0.02),
                dict(temperature=0.9, top_k=40, repetition_penalty=1.1, presence_penalty=0.5, frequency_penalty=0.3), dict(temperature=0.0, top_k=20, repetition_penalty=1.1)]
    tot = same = engaged = engaged_same = 0
    for nm, ids in prompts.items():
        if nm == "copy":
            continue
        for si, st in enumerate(SETTINGS):
            for seed in (11, 12):
                for k in (0, 2):
                    pld_set(q, False)
                    a = list(map(int, E.generate_spec(ids, n, STOP, k, seed=seed, **st)))
                    pld_set(q, True, 12, 7, True)
                    b = list(map(int, E.generate_spec(ids, n, STOP, k, seed=seed, **st)))
                    pc = int(E.e.spec_stats().get("pld_cyc", 0))
                    tot += 1
                    if pc == 0:
                        same += a == b
                    else:
                        engaged += 1
                        engaged_same += a == b
                    if pc == 0 and a != b:
                        print("DIFF without a PLD cycle:", nm, si, seed, k, flush=True)
    pld_set(q, False)
    rec(f"nohit: {tot} sampled runs PLD2 on / off; runs without a PLD cycle bitwise identical {same}/{tot - engaged}; runs where PLD fired {engaged} (identical {engaged_same}, "
        f"expected to differ)", same == tot - engaged, runs=tot, same=same, engaged=engaged)



def do_speed(E, q, rec, model, names, seeds, n, minlen):
    """Paired PLD2 off / on in one process, sampled (T 1.0, top_p 0.95, top_k 20), seeds 1..S interleaved per seed (order alternates); tok/s = (completion - 1) / engine cycle ms."""
    from pld1_gates import get_ids
    ids_of = get_ids(model, names)
    out = {}
    first = ids_of[names[0]]
    for on in (False, True):  # warm every graph key both ways
        pld_set(q, on, minlen)
        E.generate_spec(first, 64, [], 0, seed=1, **P_A)
    if "copy_textwrap" in ids_of:
        pld_set(q, True, minlen)
        E.generate_spec(ids_of["copy_textwrap"], 64, [], 0, seed=1, **P_A)
    for nm in names:
        ids = ids_of[nm]
        tot = {False: [0, 0.0, 0, 0], True: [0, 0.0, 0, 0]}  # tokens, ms, pld cycles, cycles
        per = []
        for sd in range(1, seeds + 1):
            row = {}
            for on in ((False, True) if sd % 2 else (True, False)):
                pld_set(q, on, minlen)
                o = E.generate_spec(ids, n, STOP, 0, seed=sd, **P_A)
                st = E.e.spec_stats()
                tok = len(o) - 1
                row[on] = (tok, st["ms_cycles"], int(st.get("pld_cyc", 0)), st["cycles"])
                for k in range(4):
                    tot[on][k] += row[on][k]
            per.append(100.0 * ((row[True][0] / row[True][1]) / (row[False][0] / row[False][1]) - 1.0))
        g = 100.0 * ((tot[True][0] / tot[True][1]) / (tot[False][0] / tot[False][1]) - 1.0)
        out[nm] = dict(gain=g, off_tps=1000 * tot[False][0] / tot[False][1], on_tps=1000 * tot[True][0] / tot[True][1], pld_cyc=tot[True][2], cycles=tot[True][3], per_seed=per)
        print("[%s] off %.1f tok/s  PLD2 %.1f  pooled gain %+.1f %%  (PLD cycles %d/%d; per-seed %s)" % (nm, out[nm]["off_tps"], out[nm]["on_tps"], g, tot[True][2], tot[True][3], [round(x, 1) for x in per]), flush=True)
    pld_set(q, False)
    a_names = [k for k in names if not k.startswith("copy")]
    c_names = [k for k in names if k.startswith("copy")]
    if a_names:
        so = sum(out[k]["off_tps"] for k in a_names)
        sn = sum(out[k]["on_tps"] for k in a_names)
        pooled = 100.0 * (sn / so - 1.0)
        mn = min(out[k]["gain"] for k in a_names)
        rec("speed strata / A1 prompts: pooled (sum of tok/s) %+.2f %%, minimum per-prompt pooled-over-seeds %+.2f %% (%d prompts, %d seeds)" % (pooled, mn, len(a_names), seeds), pooled >= -0.5 and mn >= -1.0, pooled=pooled, minimum=mn)
    if c_names:
        mc = sum(out[k]["gain"] for k in c_names) / len(c_names)
        rec("speed copy prompts: mean gain %+.1f %% (%s)" % (mc, ", ".join("%s %+.1f" % (k, out[k]["gain"]) for k in c_names)), mc >= 15.0, mean=mc)
    return out



def do_pcab(E, q, rec, model, names, seeds, n, minlen):
    """PC (chain skip): PLD2 on in both arms, DGXI_PLD_MTP_SKIPCHAIN off / on in one process, same seeds, interleaved. The skip is exact AND deterministic (the stand-alone chain launch reproduces
    the unskipped state), so the sampled token streams must be BIT-IDENTICAL per (prompt, seed); tok/s from engine cycle ms."""
    from pld1_gates import get_ids
    ids_of = get_ids(model, names)
    first = ids_of[names[0]]
    for sk in (0, 1):
        q.Engine.pld_skipchain(sk)
        pld_set(q, True, minlen)
        E.generate_spec(first, 64, [], 0, seed=1, **P_A)
        if "copy_textwrap" in ids_of:
            E.generate_spec(ids_of["copy_textwrap"], 64, [], 0, seed=1, **P_A)
    out = {}
    ident = tot_runs = 0
    for nm in names:
        ids = ids_of[nm]
        tot = {0: [0, 0.0, 0, 0, 0, 0], 1: [0, 0.0, 0, 0, 0, 0]}
        for sd in range(1, seeds + 1):
            res = {}
            for sk in ((0, 1) if sd % 2 else (1, 0)):
                q.Engine.pld_skipchain(sk)
                pld_set(q, True, minlen)
                o = E.generate_spec(ids, n, STOP, 0, seed=sd, **P_A)
                st = E.e.spec_stats()
                res[sk] = list(o)
                for k, v in enumerate((len(o) - 1, st["ms_cycles"], int(st.get("pld_cyc", 0)), st["cycles"], int(st.get("pc_skip", 0)), int(st.get("pc_flush", 0)))):
                    tot[sk][k] += v
            tot_runs += 1
            ident += int(res[0] == res[1])
            if res[0] != res[1]:
                print("  DIFF", nm, "seed", sd, flush=True)
        g = 100.0 * ((tot[1][0] / tot[1][1]) / (tot[0][0] / tot[0][1]) - 1.0)
        out[nm] = dict(gain=g, off_tps=1000 * tot[0][0] / tot[0][1], on_tps=1000 * tot[1][0] / tot[1][1], pld_cyc=tot[1][2], cycles=tot[1][3], skipped=tot[1][4], flushed=tot[1][5])
        print("[%s] skip off %.1f tok/s  skip on %.1f  gain %+.1f %%  (PLD cycles %d/%d, chains skipped %d, stand-alone launches %d)" % (nm, out[nm]["off_tps"], out[nm]["on_tps"], g, tot[1][2], tot[1][3], tot[1][4], tot[1][5]), flush=True)
    q.Engine.pld_skipchain(0)
    pld_set(q, False)
    rec(f"pcab: token streams bit-identical skip on vs off: {ident}/{tot_runs} runs (prompts {len(names)}, seeds {seeds})", ident == tot_runs, ident=ident, runs=tot_runs)
    sk_total = sum(v["skipped"] for v in out.values())
    rec(f"pcab: chains skipped in the on arm: {sk_total} (must be > 0)", sk_total > 0, skipped=sk_total)
    return out


def lg64(x):
    """logits as float64: the engine returns bf16 as uint16 bit patterns (the entropy diagnostic of the first version read those bits as numbers: its max p / entropy values were wrong)."""
    a = np.asarray(x).reshape(-1)
    if a.dtype == np.uint16:
        a = (a.astype(np.uint32) << 16).view(np.float32)
    elif a.dtype == np.int16:
        a = (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float64)

def pos_stats(E, ids, params, n, seed):
    """Per-position max p / entropy (nats) / support of the processed distribution (temperature, top_k, top_p) along ONE non-speculative sample of n tokens (T = 1 fast logits)."""
    e = E.e
    ids = [int(x) for x in ids]
    T = len(ids)
    h = E._prefill(ids)
    e.samp_setup(np.array(ids, dtype=np.int64), params.get("temperature", 1.0), params.get("top_k", 0), params.get("top_p", 1.0), params.get("min_p", 0.0),
                 params.get("repetition_penalty", 1.0), params.get("presence_penalty", 0.0), params.get("frequency_penalty", 0.0), seed)
    lg = lg64(e.logits(h[-1:]))
    rows = []
    tok = int(e.samp_token(e.logits(h[-1:]).reshape(-1), T - 1))
    e.fast_begin(False)
    for i in range(n):
        x = lg[:V_FULL] / max(params.get("temperature", 1.0), 1e-6)
        k = params.get("top_k", 0)
        if k and k < len(x):
            thr = np.partition(x, -k)[-k]
            x = np.where(x >= thr, x, -np.inf)
        pr = np.exp(x - x.max())
        pr /= pr.sum()
        tp = params.get("top_p", 1.0)
        if tp < 1.0:
            o = np.argsort(-pr)
            c = np.cumsum(pr[o])
            keep = o[: int(np.searchsorted(c, tp) + 1)]
            m = np.zeros_like(pr)
            m[keep] = pr[keep]
            pr = m / m.sum()
        nz = pr[pr > 0]
        rows.append((float(pr.max()), float(-(nz * np.log(nz)).sum()), int((pr > 0).sum())))
        _, lg2 = e.fast_step(tok, True, True)
        lg = lg64(lg2)
        tok = int(e.samp_token(np.asarray(lg2).reshape(-1), T + i))
    return rows


def do_entropy(E, q, rec, prompts, n=24):
    """Distinctness of seeds with PLD cycles active, and the entropy of the tested positions of the e2e prompts."""
    out = {}
    for lab, nm, params, minlen in (("copy T1 top_k20", "copy", P_A, 12), ("copy HOT T1.5 top_k50", "copy", P_HOT, 3), ("copy T2 untruncated", "copy", dict(temperature=2.0, top_k=0, top_p=1.0), 3),
                                    ("rep HOT T1.3 top_k50", "rep", P_REP, 3)):
        ids = prompts[nm]
        st = pos_stats(E, ids, params, n, 7)
        mp = [r[0] for r in st]
        en = [r[1] for r in st]
        sp = [r[2] for r in st]
        print("entropy %-26s max p per position: %s" % (lab, " ".join("%.2f" % x for x in mp)), flush=True)
        print("   entropy (nats): %s | support: %s" % (" ".join("%.2f" % x for x in en), " ".join(str(x) for x in sp)), flush=True)
        outs = set()
        outs_n = 0
        pc = 0
        pld_set(q, True, minlen, 7, False)
        for sd in range(1, 41):
            o = tuple(map(int, E.generate_spec(ids, n, [], 0, seed=sd, **params)))
            pc += int(E.e.spec_stats().get("pld_cyc", 0))
            outs.add(o)
            outs_n += 1
        pld_set(q, False)
        non = {tuple(E.generate_sampled(ids, n, [], seed=1000 + sd, **params)[:n]) for sd in range(1, 41)}
        off = {tuple(map(int, E.generate_spec(ids, n, [], 0, seed=sd, **params))) for sd in range(1, 41)}
        print("   %s: distinct outputs over 40 seeds: non-speculative %d, MTP (PLD2 off) %d, PLD2 on %d" % (lab, len(non), len(off), len(outs)), flush=True)
        pld_set(q, True, minlen, 7, False)
        o1 = tuple(map(int, E.generate_spec(ids, n, [], 0, seed=3, **params)))
        o2 = tuple(map(int, E.generate_spec(ids, n, [], 0, seed=3, **params)))
        pld_set(q, False)
        out[lab] = dict(mean_max_p=float(np.mean(mp)), mean_entropy=float(np.mean(en)), positions_with_maxp_lt_0_9=int(sum(1 for x in mp if x < 0.9)), distinct_of_40=len(outs), pld_cycles=pc, same_seed_twice=o1 == o2)
        rec("entropy/seed %s: n=%d tokens, mean max p %.3f, mean entropy %.3f nats, %d/%d positions with max p < 0.9; 40 seeds with PLD2 on give %d distinct outputs (PLD cycles %d); same seed twice identical %s" %
            (lab, n, np.mean(mp), np.mean(en), sum(1 for x in mp if x < 0.9), n, len(outs), pc, o1 == o2), o1 == o2 and pc > 0 and (len(outs) > 1 or nm == "copy" and params is P_A), distinct=len(outs), pld_cyc=pc)
    return out


def do_sampcheck(E, q, rec, prompts, name="copy", params=None, n=24, nseeds=400):
    """The base sampler (non-speculative samp_token on the T = 1 fast logits) against the exact distribution computed on the host in float64 from the SAME logits: teacher-force the emitted sequence S of a
    reference sample, p_j = softmax(logits_j / T) restricted to the top_k by value (ties kept); expected fraction of seeds that deviate at position j given an identical prefix = 1 - p_j(S_j), against the observed
    first-deviation statistics over `nseeds` non-speculative seeds."""
    params = params or P_A
    ids = [int(x) for x in prompts[name]]
    pld_set(q, False)
    S = [int(x) for x in E.generate_sampled(ids, n, [], seed=1001, **params)[:n]]
    e = E.e
    T = len(ids)
    h = E._prefill(ids)
    lg = lg64(e.logits(h[-1:]))
    e.fast_begin(False)
    rows = []
    for j in range(n):
        x = lg[:V_FULL] / params["temperature"]
        k = params.get("top_k", 0)
        if k:
            thr = np.sort(x)[-k]
            x = np.where(x >= thr, x, -np.inf)
        pr = np.exp(x - x.max())
        pr /= pr.sum()
        tp = params.get("top_p", 1.0)
        if tp < 1.0:
            o = np.argsort(-pr)
            c = np.cumsum(pr[o])
            keep = o[: int(np.searchsorted(c, tp) + 1)]
            m = np.zeros_like(pr)
            m[keep] = pr[keep]
            pr = m / m.sum()
        rows.append((float(pr.max()), float(pr[S[j]]), int(np.argmax(pr)) == S[j]))
        _, lg2 = e.fast_step(S[j], True, True)
        lg = lg64(lg2)
    first_dev = collections.Counter()
    dev_at = [0] * n
    reach = [0] * n
    for sd in range(1, nseeds + 1):
        o = [int(x) for x in E.generate_sampled(ids, n, [], seed=5000 + sd, **params)[:n]]
        for j in range(n):
            reach[j] += 1
            if o[j] != S[j]:
                dev_at[j] += 1
                break
    print("sampcheck %s %s: reference sample S (seed 1001) = %s" % (name, params, S[:n]), flush=True)
    bad = 0
    for j in range(n):
        exp = 1.0 - rows[j][1]
        obs = dev_at[j] / reach[j] if reach[j] else float("nan")
        print("  pos %2d: host max p %.3f, host p(S_j) %.3f (argmax == S_j: %s) | expected deviation %.3f | observed %d / %d = %.3f" % (j, rows[j][0], rows[j][1], rows[j][2], exp, dev_at[j], reach[j], obs), flush=True)
        if reach[j] >= 20:
            sd_ = math.sqrt(max(exp * (1 - exp), 1e-9) / reach[j])
            if abs(obs - exp) > 4 * sd_ + 0.02:
                bad += 1
    rec("sampcheck %s %s: host float64 distribution from the same logits vs non-speculative samp_token over %d seeds: positions disagreeing beyond 4 sigma + 0.02: %d of %d" % (name, params, nseeds, bad, n), bad == 0, bad=bad)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", default="")
    ap.add_argument("--mode", default="synth")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--n-tok", type=int, default=12)
    ap.add_argument("--n-synth", type=int, default=400000)
    ap.add_argument("--synth-off", type=int, default=0, help="offset of the case seeds (an independent replication)")
    ap.add_argument("--e2e-only", default="")
    ap.add_argument("--prompts", default="strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent,l14k,copy_textwrap,copy_heapq,copy_toolparse,copy_pldlive,copy_sched")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n-speed", type=int, default=256)
    ap.add_argument("--minlen", type=int, default=8)
    ap.add_argument("--max-seq-speed", type=int, default=16384)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--dv-order", default="")
    a = ap.parse_args()
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=(max(a.max_seq, a.max_seq_speed) if ('speed' in a.mode or 'pcab' in a.mode) else a.max_seq), arena_mib=6144)
    if a.dv_order:
        print("draft order:", eng.set_draft_order(a.dv_order), "ids", flush=True)
    if hasattr(q, "set_q_draft_default"):
        q.set_q_draft_default(False)  # M1 off: deterministic MTP drafts (the deployment default)
    rec = Rec()
    E = Eng(eng)
    modes = a.mode.split(",")
    t0 = time.time()
    extra = {}
    if "synth" in modes:
        extra["synth"] = do_synth(eng, rec, a.n_synth, a.synth_off)
    if any(m in modes for m in ("e2e", "seed", "nohit", "entropy", "sampcheck")):
        from q4m_spec_bench import build_prompts
        bp = build_prompts(a.model, ["chat1", "code2", "strata128", "p0", "p1"])
        prompts = {k: v[0] for k, v in bp.items()}
        prompts["copy"] = copy_prompt(a.model, "copy")
        prompts["rep"] = rep_prompt(a.model)
        print("prompt lengths", {k: len(v) for k, v in prompts.items()}, flush=True)
        # warm the graphs this build needs (K / T variants) before timing-insensitive gates
        pld_set(q, True, 3, 7, False)
        E.generate_spec(prompts["copy"], 48, [], 0, seed=1, **P_A)
        pld_set(q, False)
    if "seed" in modes:
        do_seed(E, q, rec, prompts)
    if "sampcheck" in modes:
        for nm_, pr_ in (("copy", P_A), ("copy", P_HOT), ("rep", P_REP)):
            do_sampcheck(E, q, rec, prompts, nm_, pr_)
    if "entropy" in modes:
        extra["entropy"] = do_entropy(E, q, rec, prompts)
    if "nohit" in modes:
        do_nohit(E, q, rec, {k: v for k, v in prompts.items() if k != "copy"})
    if "speed" in modes:
        extra["speed"] = do_speed(E, q, rec, a.model, a.prompts.split(","), a.seeds, a.n_speed, a.minlen)
    if "pcab" in modes:
        extra["pcab"] = do_pcab(E, q, rec, a.model, a.prompts.split(","), a.seeds, a.n_speed, a.minlen)
    if "e2e" in modes:
        only = {int(x) for x in a.e2e_only.split(",") if x} or None
        do_e2e(E, q, rec, a.model, a.n, a.n_tok, only, prompts)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(rows=rec.rows, **extra), open(a.out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    bad = [r for r in rec.rows if not r["ok"]]
    print(f"==== {len(rec.rows) - len(bad)}/{len(rec.rows)} passed in {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
