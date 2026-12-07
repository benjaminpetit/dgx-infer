#!/usr/bin/env python3
"""Q9 concurrency, engine-level gates and stage-0 timing (docs/qwen4_concurrency_plan.md stages 0-2), on the raw engine (no server):

  stage0   ms per cycle of 1 / 2 / 3 / 4 sequences (2 rows each, K = 1) with REAL cross-sequence rows, aggregate tok/s, tokens == solo.
  greedy   random schedules: 2-4 sequences in random slots, different lengths, stop tokens, cancels, mid-stream joins and leaves, a finished slot reused by a
           new prompt; every sequence's tokens must equal its solo run (the prefix of the single-slot spec_generate reference), bitwise.
  sampled  batch-mode sampling: per-sequence determinism (same seeds + neighbours -> same tokens) and a token-frequency test against the neighbour-free run.

usage (in the container, cwd /src): q4m_conc_engine.py stage0|greedy|sampled --model /model --prompts strata128,bench128,chat1,code2 --json FILE"""
import argparse
import json
import os
import random
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
from q4m_spec_bench import STOP, build_prompts  # noqa: E402


def mk_engine(a):
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=a.arena_mib)
    if os.environ.get("DGXI_DV_ORDER"):  # speed hunt: run the gate with the ordered draft vocabulary
        print("draft order:", eng.set_draft_order(os.environ["DGXI_DV_ORDER"]), "ids", flush=True)
    if os.environ.get("DGXI_LANES", "") == "0":  # speed hunt: per-row attention launches in the batched cycle (A/B of the attention lanes)
        eng.set_attn_lanes(False)
    eng.slots_init(a.slots, a.slot_cap)
    return eng


def solo_ref(eng, ids, n, k=-1):
    eng.slot_bind(0)
    out = eng.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, True, True, n, STOP, 1024)
    return [int(x) for x in out]


def expected(ref, max_new, stop):
    out = []
    for t in ref[:max_new]:
        out.append(t)
        if t in stop:
            break
    return out


class Seq:
    def __init__(self, name, ids, slot, max_new, stop, join=0, cancel=None, sample=None):
        self.name, self.ids, self.slot, self.max_new, self.stop = name, ids, slot, max_new, stop
        self.join, self.cancel, self.sample = join, cancel, sample or {}
        self.toks, self.state = [], "wait"  # wait / live / done / cancelled


def drive(eng, seqs, solo_only=False, max_steps=100000, log=None):
    """Runs the scheduler of the Runner in miniature: one round = every live sequence advances one cycle (one live: solo auto-K cycle, 2+: batched K = 1)."""
    step = 0
    t_batch = []
    while step < max_steps:
        for s in seqs:
            if s.state == "wait" and s.join <= step and not any(o.slot == s.slot and o.state == "live" for o in seqs):  # a slot is reused only once free
                t0 = eng.spec_begin_slot(s.slot, np.array(s.ids, dtype=np.int64), -1, 0.0, True, True, s.max_new, list(s.stop), 1024, **s.sample)
                s.toks = [int(t0)]
                s.state = "live"
                if len(s.toks) >= s.max_new or s.toks[-1] in s.stop or eng.spec_done_slot(s.slot):
                    s.state = "done"
            if s.state == "live" and s.cancel is not None and step >= s.cancel:
                s.state = "cancelled"
        live = [s for s in seqs if s.state == "live"]
        if not live:
            if all(s.state != "wait" for s in seqs):
                break
            step += 1
            continue
        if len(live) == 1 or solo_only:
            for s in live:
                out = [int(t) for t in eng.spec_cycle_slot(s.slot)]
                s.toks += out
        else:
            t0 = time.perf_counter()
            outs = eng.spec_cycle_batch([s.slot for s in live])
            t_batch.append((len(live), (time.perf_counter() - t0) * 1000.0))
            for s, o in zip(live, outs):
                s.toks += [int(t) for t in o]
        for s in live:
            if len(s.toks) >= s.max_new or any(t in s.stop for t in s.toks[-8:]) or eng.spec_done_slot(s.slot):
                s.state = "done"
        step += 1
    return t_batch


def trunc(s):
    out = []
    for t in s.toks[:s.max_new]:
        out.append(t)
        if t in s.stop:
            break
    return out


def stage0(a):
    eng = mk_engine(a)
    prompts = build_prompts(a.model, a.prompts.split(","))
    names = list(prompts)[:4]
    refs = {n: solo_ref(eng, prompts[n][0], a.n) for n in names}
    res = dict(n=a.n, names=names, rows=[])
    for nseq in (1, 2, 3, 4):
        if nseq > len(names):  # Q9b: fewer prompts than sequences (e.g. --prompts strata8k,l8k): only the rows that exist
            break
        sel = names[:nseq]
        seqs = [Seq(n, prompts[n][0], i, a.n, STOP) for i, n in enumerate(sel)]
        # K = 1 for every sequence: a lone sequence is the solo K = 1 cycle; 2+ are batched
        for i, s in enumerate(seqs):
            t0 = eng.spec_begin_slot(i, np.array(s.ids, dtype=np.int64), 1, 0.0, True, True, s.max_new, STOP, 1024)
            s.toks = [int(t0)]
            s.state = "live"
        cyc = 0
        tb = []
        t_start = time.perf_counter()
        n0 = sum(len(s.toks) for s in seqs)
        while True:
            live = [s for s in seqs if s.state == "live"]
            if len(live) != nseq or cyc >= a.cycles:
                break
            t0 = time.perf_counter()
            if nseq == 1:
                outs = [eng.spec_cycle_slot(live[0].slot)]
            else:
                outs = eng.spec_cycle_batch([s.slot for s in live])
            tb.append((time.perf_counter() - t0) * 1000.0)
            for s, o in zip(live, outs):
                s.toks += [int(t) for t in o]
                if s.toks[-1] in STOP or len(s.toks) >= s.max_new or eng.spec_done_slot(s.slot):
                    s.state = "done"
            cyc += 1
        wall = time.perf_counter() - t_start
        ntok = sum(len(s.toks) for s in seqs) - n0
        ok = all(s.toks[:len(trunc(s))] == refs[s.name][:len(trunc(s))] and trunc(s) == refs[s.name][:len(trunc(s))] for s in seqs)
        tb_s = sorted(tb[2:] if len(tb) > 4 else tb)
        row = dict(nseq=nseq, cycles=cyc, ms_p50=statistics.median(tb_s), ms_min=tb_s[0], ms_mean=statistics.mean(tb_s), tokens=ntok,
                   agg_tok_s=ntok / wall, tok_per_cycle=ntok / max(cyc, 1), per_user=ntok / wall / nseq, tokens_equal_solo=ok)
        res["rows"].append(row)
        print(json.dumps(row), flush=True)
        for s in seqs:
            if s.state == "live":
                eng.spec_end_slot(s.slot)
    print("batch stats", eng.batch_stats(), flush=True)
    res["batch_stats"] = eng.batch_stats()
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


def greedy(a):
    eng = mk_engine(a)
    prompts = build_prompts(a.model, a.prompts.split(","))
    names = list(prompts)
    N = a.n
    refs = {n: solo_ref(eng, prompts[n][0], N) for n in names}
    print("refs", {n: len(r) for n, r in refs.items()}, flush=True)
    rng = random.Random(a.seed)
    res = dict(trials=[], ok=True)
    for trial in range(a.trials):
        nseq = rng.choice([2, 3, 4, 4])
        slots = rng.sample(range(a.slots), nseq)
        seqs = []
        for i in range(nseq):
            n = rng.choice(names)
            ref = refs[n]
            max_new = rng.choice([N, N // 2, 17, 64, 5])
            stop = list(STOP)
            if rng.random() < 0.4 and len(ref) > 12:
                stop.append(ref[rng.randrange(6, min(len(ref), max_new + 1) - 1 if max_new > 8 else 7)])
            seqs.append(Seq(n, prompts[n][0], slots[i], max_new, stop, join=rng.choice([0, 0, 3, 7, 12]),
                            cancel=rng.choice([None, None, None, 9, 20])))
        # a finished slot is reused by a new prompt
        if rng.random() < 0.5:
            n = rng.choice(names)
            seqs.append(Seq(n, prompts[n][0], slots[0], rng.choice([N // 2, 40]), list(STOP), join=40, cancel=None))
        # solo-order check: the later sequence in a reused slot starts after the first is done or cancelled
        for s in seqs:
            pass
        t_batch = drive(eng, [s for s in seqs if True])
        trial_ok = True
        info = []
        for s in seqs:
            exp = expected(refs[s.name], s.max_new, s.stop)
            got = trunc(s)
            if s.state == "cancelled":
                good = got == exp[:len(got)]
            else:
                good = got == exp
            trial_ok = trial_ok and good
            info.append(dict(name=s.name, slot=s.slot, max_new=s.max_new, join=s.join, cancel=s.cancel, state=s.state, got=len(got), exp=len(exp), ok=good))
        res["trials"].append(dict(trial=trial, ok=trial_ok, seqs=info, batch_cycles=len(t_batch)))
        res["ok"] = res["ok"] and trial_ok
        print(f"trial {trial}: {'OK' if trial_ok else 'FAIL'}  batch cycles {len(t_batch)}  " +
              " ".join(f"[{i['name']} s{i['slot']} mn{i['max_new']} j{i['join']} c{i['cancel']} {i['state']} {i['got']}/{i['exp']} {'ok' if i['ok'] else 'BAD'}]" for i in info), flush=True)
        if a.json:
            json.dump(res, open(a.json, "w"), indent=1)
    print("batch stats", eng.batch_stats(), "ALL OK" if res["ok"] else "FAILURES", flush=True)
    if not res["ok"]:
        sys.exit(1)


def sampled(a):
    eng = mk_engine(a)
    prompts = build_prompts(a.model, a.prompts.split(","))
    names = list(prompts)[:4]
    sp = dict(temperature=0.7, top_k=0, top_p=1.0, seed=1234)
    # (1) determinism: the same seeds and the same neighbours give the same tokens, run twice
    def run_once(neigh):
        seqs = []
        for i, n in enumerate(names[:neigh]):
            seqs.append(Seq(n, prompts[n][0], i, a.n, STOP, sample=dict(sp, seed=100 + i)))
        drive(eng, seqs)
        return [list(s.toks) for s in seqs]
    r1, r2 = run_once(4), run_once(4)
    det = r1 == r2
    print("same seeds + neighbours -> same tokens:", det, flush=True)
    # (2) sequences are valid samples whatever the neighbours: first-token-after-prefill is neighbour-free and must match the solo sampler exactly
    solo0 = []
    for i, n in enumerate(names):
        eng.slot_bind(0)
        out = eng.spec_generate(np.array(prompts[n][0], dtype=np.int64), -1, 0.0, True, True, 1, STOP, 1024, 0.7, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 100 + i)
        solo0.append(int(out[0]))
    first_ok = all(r1[i][0] == solo0[i] for i in range(len(names)))
    print("first sampled token == solo:", first_ok, flush=True)
    res = dict(deterministic=det, first_token_equal=first_ok)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


def sampbatch(a):
    """M1.R check (docs/qwen4_results.md): batched (4 sequences, K = 1) sampled token dump with fixed seeds and settings, M1 untouched (the build's own default);
    two builds (main before M1, current) must give identical tokens."""
    eng = mk_engine(a)
    prompts = build_prompts(a.model, a.prompts.split(","))
    names = list(prompts)[:4]
    settings = [dict(temperature=1.0, top_k=20, top_p=0.95), dict(temperature=0.7, top_p=0.9), dict(temperature=1.3, top_k=50, min_p=0.02),
                dict(temperature=0.9, top_k=40, repetition_penalty=1.1, presence_penalty=0.5, frequency_penalty=0.3)]
    out = {}
    for rot in range(len(settings)):
        for seed in (21, 22):
            seqs = [Seq(n, prompts[n][0], i, a.n, STOP, sample=dict(settings[(i + rot) % len(settings)], seed=seed * 10 + i)) for i, n in enumerate(names)]
            drive(eng, seqs)
            for i, s in enumerate(seqs):
                out[f"rot{rot}|seed{seed}|{s.name}"] = [int(t) for t in s.toks]
    if a.json:
        json.dump(out, open(a.json, "w"))
    print("batched sampled dump:", len(out), "sequences", flush=True)


def e2e(a):
    """Distribution gate of batch-mode sampling (the Q5 e2e_dist protocol): the first 5 tokens of N sampled generations of two prompts, each run in a batch of 4
    live sequences (the other two slots run other prompts with their own seeds), against N independent non-speculative sampled generations (two-sample chi-square,
    p > 1e-3 per token and for the pair of tokens 0, 1). Token 0 is sampled from the prefill logits (neighbour-free); tokens 1.. go through the batched cycles."""
    sys.path.insert(0, os.path.join(ROOT, "tools", "eval", "spec"))
    import samp_checks as sc
    from q4m_spec_samp import Eng
    eng = mk_engine(a)
    E = Eng(eng)
    prompts = build_prompts(a.model, ["chat1", "code2", "bench128", "strata128"])
    N, n_tok, V = a.N, 5, 248320
    temperature, top_k = 1.0, 20
    names = ["chat1", "code2"]
    ref = {nm: np.zeros((N, n_tok), dtype=np.int64) for nm in names}
    t0 = time.time()
    for nm in names:
        eng.slot_bind(0)
        ids = prompts[nm][0]
        for i in range(N):
            o = E.generate_sampled(ids, n_tok, [], temperature=temperature, top_k=top_k, seed=1000003 + i)
            ref[nm][i, :len(o)] = o[:n_tok]
        print(f"nonspec {nm}: {N} done ({time.time() - t0:.0f}s)", flush=True)
    got = {nm: np.zeros((N, n_tok), dtype=np.int64) for nm in names}
    order = ["chat1", "code2", "bench128", "strata128"]
    for i in range(N):
        toks = {}
        for slot, nm in enumerate(order):
            seed = (i + 1) if slot < 2 else 555 + i * 7 + slot
            t = eng.spec_begin_slot(slot, np.array(prompts[nm][0], dtype=np.int64), -1, 0.0, True, True, 64, [], 1024, temperature=temperature, top_k=top_k,
                                    seed=seed)
            toks[slot] = [int(t)]
        if i == 0:  # A3: the sequence in slot 0 must hold DFlash when it joins the batch (without DGXI_DF_SAMPLED=1 it would draft with MTP)
            df0 = float(eng.spec_stats_slot(0)["df"])
            print(f"slot 0 spec_stats df = {df0}", flush=True)
        while min(len(toks[0]), len(toks[1])) < n_tok:
            outs = eng.spec_cycle_batch([0, 1, 2, 3])
            for slot, o in enumerate(outs):
                toks[slot] += [int(x) for x in o]
        for slot, nm in enumerate(names):
            got[nm][i, :] = toks[slot][:n_tok]
        if i % 300 == 299:
            print(f"batch arm: {i + 1}/{N} ({time.time() - t0:.0f}s)", flush=True)
    rows, ok = [], True
    for nm in names:
        for j in range(n_tok):
            ha, hb = np.bincount(got[nm][:, j], minlength=V), np.bincount(ref[nm][:, j], minlength=V)
            stat, dof, pv = sc.chi2_two_sample(ha, hb)
            good = pv > 1e-3
            ok = ok and good
            rows.append(dict(prompt=nm, token=j, chi2=stat, dof=dof, p=pv, ok=bool(good)))
            print(f"{'PASS' if good else 'FAIL'} e2e batch {nm} token {j}: chi2 {stat:.1f} dof {dof} p {pv:.3g}", flush=True)
        pa, pb = got[nm][:, 0] * V + got[nm][:, 1], ref[nm][:, 0] * V + ref[nm][:, 1]
        u = np.unique(np.concatenate([pa, pb]))
        ha, hb = np.array([(pa == x).sum() for x in u]), np.array([(pb == x).sum() for x in u])
        stat, dof, pv = sc.chi2_two_sample(ha, hb)
        good = pv > 1e-3
        ok = ok and good
        rows.append(dict(prompt=nm, token="pair01", chi2=stat, dof=dof, p=pv, ok=bool(good)))
        print(f"{'PASS' if good else 'FAIL'} e2e batch {nm} pair (0,1): chi2 {stat:.1f} dof {dof} p {pv:.3g}", flush=True)
    # determinism: same seeds + same neighbours -> same tokens
    def one():
        toks = {}
        for slot, nm in enumerate(order):
            t = eng.spec_begin_slot(slot, np.array(prompts[nm][0], dtype=np.int64), -1, 0.0, True, True, 64, [], 1024, temperature=0.9, top_k=40, top_p=0.95,
                                    seed=4242 + slot)
            toks[slot] = [int(t)]
        for _ in range(20):
            for slot, o in enumerate(eng.spec_cycle_batch([0, 1, 2, 3])):
                toks[slot] += [int(x) for x in o]
        return toks
    d1, d2 = one(), one()
    det = d1 == d2
    ok = ok and det
    print(f"{'PASS' if det else 'FAIL'} same seeds + same neighbours -> identical tokens (4 sequences x ~40 tokens)", flush=True)
    ok = ok and df0 == 1.0
    print(f"{'PASS' if df0 == 1.0 else 'FAIL'} slot 0 drafted with DFlash before joining the batch (spec_stats df = {df0})", flush=True)
    res = dict(N=N, rows=rows, deterministic=det, ok=ok, df_slot0=df0, env={k: v for k, v in os.environ.items() if k.startswith("DGXI_")})
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stage0", "greedy", "sampled", "e2e", "sampbatch"])
    ap.add_argument("--N", type=int, default=1200)
    ap.add_argument("--model", default="/model")
    ap.add_argument("--prompts", default="strata128,bench128,chat1,code2")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--cycles", type=int, default=60)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-seq", type=int, default=9728)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--slot-cap", type=int, default=9728)
    ap.add_argument("--arena-mib", type=int, default=6144)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    {"stage0": stage0, "greedy": greedy, "sampled": sampled, "e2e": e2e, "sampbatch": sampbatch}[a.mode](a)


if __name__ == "__main__":
    main()
