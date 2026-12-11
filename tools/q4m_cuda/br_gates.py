#!/usr/bin/env python3
"""BR (batched row allocator, docs/qwen4_results.md "BR") engine-level gates, in the container (cwd /src, model /model).

  greedy   q4m_conc_engine.py's random-schedule greedy gate (every sequence of a batch == its solo run, bitwise) with the copy prompts added (PLD fires in batch) and the
           environment of the caller (DGXI_BATCH_ROWS=1 policy, =2 random row-mix stress seam, DGXI_PLD_MTP=1 ...).
  seed     batched sampled runs: same seeds + same neighbours twice -> identical tokens; graph == eager (the lazily captured per-pattern graphs against the eager launches).
  ref      non-speculative sampled reference arms (N generations of n_tok tokens per arm, tokens saved to --out .npz).
  e2e      batched arms: the sequences of a batch run different (prompt, sampler) arms at once; each sequence's first n_tok tokens over N independent batches against the
           matching reference (two-sample chi-square per token and per token pair, Holm alpha 0.01, raw p > 1e-3; PLD firing in batch is required).
Limits are fixed here before the first run and are not changed afterwards.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (ROOT, HERE, os.path.join(ROOT, "tools", "bench"), os.path.join(ROOT, "tools", "q4m_dflash"), os.path.join(ROOT, "tools", "eval", "spec")):
    sys.path.insert(0, p)

import q4m_conc_engine as qc  # noqa: E402
import pld1_gates as pg  # noqa: E402
import pld2_gates as p2  # noqa: E402

V = 248320
ALPHA = 0.01

ARMS = {  # name: (prompt, sampler params, PLD minlen)
    "rep": ("rep", dict(temperature=1.3, top_k=50, top_p=0.95), 3),
    "hot": ("copy", dict(temperature=1.5, top_k=50, top_p=1.0), 3),
    "allp": ("copy", dict(temperature=1.3, top_k=0, top_p=0.95, min_p=0.01, presence_penalty=0.8, frequency_penalty=0.8, repetition_penalty=1.1), 3),
    "chat": ("chat1", dict(temperature=1.0, top_k=20, top_p=0.95), 3),
    "edit": ("copy", dict(temperature=1.0, top_k=20, top_p=0.95), 8),
}


def patch_prompts():
    orig = qc.build_prompts

    def bp(model, names):
        base = [n for n in names if n not in pg.COPY]
        out = dict(orig(model, base)) if base else {}
        for n in names:
            if n in pg.COPY:
                out[n] = (pg.copy_ids(model, n), "copy")
        return {n: out[n] for n in names}
    qc.build_prompts = bp


def arm_prompts(model):
    from q4m_spec_bench import build_prompts
    bp = build_prompts(model, ["chat1", "code2", "strata128"])
    pr = {k: v[0] for k, v in bp.items()}
    pr["copy"] = p2.copy_prompt(model, "copy")
    pr["rep"] = p2.rep_prompt(model)
    return pr


def holm(ps, alpha=ALPHA):
    ps = sorted(ps)
    m = len(ps)
    rej = []
    for i, (p, nm) in enumerate(ps):
        if p <= alpha / (m - i):
            rej.append(nm)
        else:
            break
    return rej, ps[0], m


def mk(a):
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=a.arena_mib)
    if a.dv_order:
        eng.set_draft_order(a.dv_order)
    if hasattr(q, "set_q_draft_default"):
        q.set_q_draft_default(False)  # M1 off (deployment)
    eng.slots_init(a.slots, a.slot_cap)
    return q, eng


def pld_set(q, minlen, on=True):
    q.Engine.pld_set(False, int(minlen), 7, True, False, 1 if on else 0, int(minlen))


def do_ref(a):
    q, eng = mk(a)
    E = p2.Eng(eng)
    pr = arm_prompts(a.model)
    out = {}
    for nm in a.arms.split(","):
        pn, params, ml = ARMS[nm]
        res = np.zeros((a.N, a.n_tok), dtype=np.int64)
        t0 = time.time()
        pld_set(q, ml, False)
        eng.slot_bind(0)
        for i in range(a.N):
            o = E.generate_sampled(pr[pn], a.n_tok, [], seed=5000 + 97 * sum(map(ord, nm)) + i * 13, **params)
            res[i, :len(o)] = o[:a.n_tok]
            if i % 500 == 499:
                print(f"ref {nm}: {i + 1}/{a.N} ({time.time() - t0:.0f}s)", flush=True)
        out[nm] = res
        np.savez(a.out, **out)
    print("refs saved", a.out, flush=True)


def run_batch(eng, pr, seqs, i, n_tok, graph=True):
    """One batch of the arms in `seqs` (list of arm names, slot k = seqs[k]) with seeds from index i; returns tokens per slot (>= n_tok, from the batched cycles)."""
    toks = {}
    for slot, nm in enumerate(seqs):
        pn, params, ml = ARMS[nm]
        t = eng.spec_begin_slot(slot, np.array(pr[pn], dtype=np.int64), -1, 0.0, graph, graph, 400, [], 1024, seed=777000 + 1000003 * (slot + 1) + i * 7, **params)
        toks[slot] = [int(t)]
    while min(len(v) for v in toks.values()) < n_tok:
        outs = eng.spec_cycle_batch(list(range(len(seqs))))
        for slot, o in enumerate(outs):
            toks[slot] += [int(x) for x in o]
    return toks


def do_e2e(a):
    import samp_checks as sc
    q, eng = mk(a)
    pr = arm_prompts(a.model)
    refs = np.load(a.refs)
    runs = [r.split("+") for r in a.runs.split(",")]  # e.g. rep+hot+allp  rep+hot
    rows, ok_all = [], True
    pld_set(q, 3, True)
    for ri, seqs in enumerate(runs):
        # the PLD threshold is global: arms with different thresholds run in different runs (edit arm: 8)
        pld_set(q, max(ARMS[s][2] for s in seqs), True)
        got = {k: np.zeros((a.N, a.n_tok), dtype=np.int64) for k in range(len(seqs))}
        t0 = time.time()
        st0 = eng.batch_stats()
        for i in range(a.N):
            toks = run_batch(eng, pr, seqs, i + ri * 100000, a.n_tok)
            for k in range(len(seqs)):
                got[k][i, :] = toks[k][:a.n_tok]
            if i % 500 == 499:
                print(f"run {'+'.join(seqs)}: {i + 1}/{a.N} ({time.time() - t0:.0f}s)", flush=True)
        st1 = eng.batch_stats()
        d = {k: st1.get(k, 0) - st0.get(k, 0) for k in ("br_cyc", "br_pld_seq", "br_pld_drafts", "br_pld_acc", "br_chain_seq", "cycles")}
        d.update({f"T{t}": st1.get(f"br_T{t}", 0) - st0.get(f"br_T{t}", 0) for t in range(2, 9)})
        d.update({f"R{t}": st1.get(f"br_R{t}", 0) - st0.get(f"br_R{t}", 0) for t in range(2, 17)})  # TC2: cycles by total rows
        print("batch counters", d, flush=True)
        for k, nm in enumerate(seqs):
            ref = refs[nm]
            ps = []
            for j in range(a.n_tok):
                stat, dof, pv = sc.chi2_two_sample(np.bincount(got[k][:, j], minlength=V), np.bincount(ref[:, j], minlength=V))
                ps.append((pv, f"token{j}"))
            for j in range(a.n_tok - 1):
                pa, pb = got[k][:, j] * V + got[k][:, j + 1], ref[:, j] * V + ref[:, j + 1]
                u = np.unique(np.concatenate([pa, pb]))
                ha = np.array([(pa == x).sum() for x in u])
                hb = np.array([(pb == x).sum() for x in u])
                stat, dof, pv = sc.chi2_two_sample(ha, hb)
                ps.append((pv, f"pair{j}"))
            rej, mn, m = holm(ps)
            good = (not rej) and all(p > 1e-3 for p, _ in ps)
            ok_all = ok_all and good
            print(f"{'PASS' if good else 'FAIL'} e2e batch [{'+'.join(seqs)}] slot {k} arm {nm}: N={a.N}, {m} tests, Holm alpha {ALPHA}, rejections {len(rej)}, smallest p {mn[0]:.3g} at {mn[1]}", flush=True)
            rows.append(dict(run="+".join(seqs), slot=k, arm=nm, N=a.N, tests=m, rejected=len(rej), smallest_p=float(mn[0]), where=mn[1], ok=bool(good), counters=d))
        fired = d["br_pld_seq"] > 0
        ok_all = ok_all and fired
        print(f"{'PASS' if fired else 'FAIL'} PLD rows fired in the batched cycles of run {'+'.join(seqs)}: {d['br_pld_seq']} sequence-cycles, {d['br_pld_drafts']} drafts, {d['br_pld_acc']} accepted", flush=True)
    pld_set(q, 12, False)
    if a.json:
        json.dump(dict(rows=rows, ok=ok_all, env={k: v for k, v in os.environ.items() if k.startswith("DGXI_")}), open(a.json, "w"), indent=1, default=str)
    sys.exit(0 if ok_all else 1)


def do_seed(a):
    q, eng = mk(a)
    pr = arm_prompts(a.model)
    pld_set(q, 3, True)
    ok = True
    for seqs in (["rep", "hot"], ["rep", "hot", "allp"], ["hot", "chat", "rep", "allp"], ["edit", "chat"]):
        pld_set(q, max(ARMS[s][2] for s in seqs), True)
        res = []
        for graph in (True, True, False):
            st0 = eng.batch_stats()
            t = run_batch(eng, pr, seqs, 5, 40, graph)
            # more cycles
            for _ in range(15):
                for slot, o in enumerate(eng.spec_cycle_batch(list(range(len(seqs))))):
                    t[slot] += [int(x) for x in o]
            st1 = eng.batch_stats()
            res.append(t)
        same = res[0] == res[1]
        ge = res[0] == res[2]
        pc = st1["br_pld_seq"] - st0["br_pld_seq"]
        ok = ok and same and ge
        print(f"{'PASS' if same else 'FAIL'} same seeds + same neighbours -> identical tokens {seqs}", flush=True)
        print(f"{'PASS' if ge else 'FAIL'} graph == eager {seqs} (PLD sequence-cycles in the last run {pc}; batch stats br_cyc {st1['br_cyc']}, patterns {st1['br_patterns']}, lazy captures {st1['br_lazy_cap']} {st1['br_lazy_ms']:.0f} ms)", flush=True)
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["greedy", "seed", "ref", "e2e"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--prompts", default="strata128,bench128,chat1,code2,copy_textwrap,copy_heapq,copy_toolparse,copy_sched")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--N", type=int, default=3000)
    ap.add_argument("--n-tok", type=int, default=12)
    ap.add_argument("--arms", default="rep,hot,allp")
    ap.add_argument("--runs", default="rep+hot+allp,rep+hot")
    ap.add_argument("--refs", default="")
    ap.add_argument("--max-seq", type=int, default=9728)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--slot-cap", type=int, default=9728)
    ap.add_argument("--arena-mib", type=int, default=6144)
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.mode == "greedy":
        patch_prompts()
        qc.greedy(a)
    elif a.mode == "seed":
        do_seed(a)
    elif a.mode == "ref":
        do_ref(a)
    else:
        do_e2e(a)


if __name__ == "__main__":
    main()
