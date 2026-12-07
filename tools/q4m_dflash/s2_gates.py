#!/usr/bin/env python3
"""S2 gates of the DFlash2 drafter in the q4m engine (docs/qwen4_dflash_plan.md S2, docs/qwen4_results.md "S2"). Runs inside the GPU window (engine module _dgxi_q4m).

  smoke    one prompt, DFlash k = 3 against generate_fast (bitwise) and tokens per round
  exact    gate S2-exact: greedy DFlash output == non-speculative output (generate_fast) bitwise; prompts, k, graph / eager, draft head sizes
  acc      gate S2-acc: per-position acceptance P(accepted >= i) and tokens per round at k = 3 on the 6 Strata prompts + p0..p4 (greedy, <= 256 tokens, EOS stop)
  speed    gate S2-speed: solo greedy tok/s (Strata protocol: stop at EOS, n = 256, tok/s = (len(out) - 1) / decode ms, median of 3) DFlash k against MTP auto-K, same process
  dump     per-cycle dump (tap rows, drafts, candidates) for the CPU-reference comparison (s2_cmp.py)

usage: s2_gates.py MODE --model /model --ckpt /ckpt [--prompts a,b] [--k 3] [--dv 32768] [--dv-order FILE] [--out FILE]"""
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
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_cuda"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
from q4m_spec_bench import STOP, build_prompts  # noqa: E402

SIX = ["strata128", "bench128", "chat1", "code2", "strata8k", "l8k"]
PS = ["p0", "p1", "p2", "p3", "p4"]
VLLM = {"strata": [0.775, 0.538, 0.360], "p": [0.776, 0.578, 0.398]}  # S1 (vLLM, block_input tap, greedy, k = 3)


def prefill(eng, ids, chunk=1024):
    eng.reset()
    eng.mtp_reset()
    h = None
    for c0 in range(0, len(ids), chunk):
        h, _ = eng.prefill(np.array(ids[c0:c0 + chunk], dtype=np.int64), -1, chunk, 1)
    return h


def gen_fast(eng, ids, n, stop):
    h = prefill(eng, ids)
    t0 = int(eng.argmax_logits(h[-1:])[0])
    eng.fast_begin(False)
    out = [t0] + [int(x) for x in eng.fast_generate(t0, n - 1, True)] if n > 1 else [t0]
    for i, t in enumerate(out):
        if t in stop:
            return out[:i + 1]
    return out


def gen_spec(q, eng, ids, n, k, dv, graph=True, df=True, stop=STOP):
    q.set_dflash_default(df)
    out = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, graph, True, n, list(stop), 1024, draft_vocab=dv)]
    return out


def mk(a):
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    if a.dv_order:
        print("draft order:", eng.set_draft_order(a.dv_order), "ids", flush=True)
    eng.df_load(a.ckpt)
    print("drafter loaded", eng.df_info(), flush=True)
    return q, eng


def se(p, n):
    return math.sqrt(max(p * (1 - p), 0.0) / max(n, 1))


def stats_row(eng):
    st = eng.spec_stats()
    cyc = st["cycles"]
    return dict(cycles=cyc, tokens=st["tokens"], tok_per_round=st["tok_per_cycle"],
                acc=[st[f"acc{i}"] for i in range(1, 8)], ms_cycles=st["ms_cycles"], ms_per_cycle=st["ms_cycles"] / max(cyc, 1), begin_ms=st["ms_begin"])


def do_smoke(a, q, eng):
    prompts = build_prompts(a.model, [p for p in a.prompts.split(",")])
    for nm, (ids, _k) in prompts.items():
        ref = gen_fast(eng, ids, 128, STOP)
        out = gen_spec(q, eng, ids, 128, 3, a.dv)
        st = stats_row(eng)
        print(f"[{nm}] equal={out == ref[:len(out)] and len(out) == len(ref)} len {len(out)}/{len(ref)} tok/round {st['tok_per_round']:.2f} acc {[round(x / max(st['cycles'], 1), 3) for x in st['acc'][:3]]}", flush=True)


def do_exact(a, q, eng):
    prompts = build_prompts(a.model, a.prompts.split(","))
    ks = [int(x) for x in a.k.split(",")]
    rows = []
    bad = 0
    for nm, (ids, _k) in prompts.items():
        ref = gen_fast(eng, ids, a.n, STOP)
        for k in ks:
            for dv in [int(x) for x in a.dv.split(",")]:
                for graph in (True, False):
                    if not graph and (k != 3 or dv != int(a.dv.split(",")[0])):
                        continue
                    out = gen_spec(q, eng, ids, a.n, k, dv, graph)
                    ok = out == ref
                    bad += (not ok)
                    st = stats_row(eng)
                    rows.append(dict(prompt=nm, k=k, dv=dv, graph=graph, ok=ok, n=len(out), tok_per_round=st["tok_per_round"]))
                    print(f"[{nm}] k={k} dv={dv} {'graph' if graph else 'eager'}: {'OK' if ok else 'MISMATCH'} ({len(out)} tokens, {st['tok_per_round']:.2f} tok/round)", flush=True)
                    if not ok:
                        i = next((j for j in range(min(len(out), len(ref))) if out[j] != ref[j]), min(len(out), len(ref)))
                        print("   first difference at token", i, flush=True)
    print(f"==== exactness: {len(rows) - bad}/{len(rows)} sequences identical", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    return bad == 0


def do_acc(a, q, eng):
    names = a.prompts.split(",")
    prompts = build_prompts(a.model, names)
    k = int(a.k.split(",")[0])
    res = dict(rows=[], k=k)
    for dv in [int(x) for x in a.dv.split(",")]:
        # warm-up graph capture
        gen_spec(q, eng, prompts[names[0]][0], 32, k, dv)
        per = {}
        for nm in names:
            ids = prompts[nm][0]
            out = gen_spec(q, eng, ids, a.n, k, dv)
            st = stats_row(eng)
            per[nm] = dict(**st, completion=len(out), P=len(ids))
            c = max(st["cycles"], 1)
            print(f"[dv={dv}] {nm}: {st['cycles']:.0f} rounds, tok/round {st['tok_per_round']:.3f}, P(acc>=i) " + " / ".join(f"{st['acc'][i] / c:.3f}" for i in range(k)), flush=True)
        for grp, ns in (("strata", [x for x in SIX if x in per]), ("p", [x for x in PS if x in per])):
            if not ns:
                continue
            rounds = sum(per[n]["cycles"] for n in ns)
            toks = sum(per[n]["tokens"] for n in ns)
            pp = [sum(per[n]["acc"][i] for n in ns) / rounds for i in range(k)]
            mean_of_prompts = statistics.mean(per[n]["tok_per_round"] for n in ns)
            row = dict(group=grp, dv=dv, rounds=rounds, pooled_tok_per_round=toks / rounds, mean_of_prompts_tok_per_round=mean_of_prompts, per_pos=pp,
                       se=[se(p, rounds) for p in pp], vllm=VLLM[grp][:k], diff_pp=[100 * (pp[i] - VLLM[grp][i]) for i in range(min(k, 3))])
            res["rows"].append(row)
            print(f"== dv={dv} {grp}: rounds {rounds}  tok/round pooled {toks / rounds:.3f} mean-of-prompts {mean_of_prompts:.3f}", flush=True)
            for i in range(min(k, 3)):
                print(f"   P(acc>={i + 1}) = {pp[i]:.3f} +- {se(pp[i], rounds):.3f}   vLLM {VLLM[grp][i]:.3f}   diff {100 * (pp[i] - VLLM[grp][i]):+.1f} pp", flush=True)
        res.setdefault("per_prompt", {})[str(dv)] = per
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


def do_speed(a, q, eng):
    names = a.prompts.split(",")
    prompts = build_prompts(a.model, names)
    ks = [int(x) for x in a.k.split(",")]
    dvs = [int(x) for x in a.dv.split(",")]
    res = dict(rows=[])
    first = prompts[names[0]][0]
    for dv in dvs:
        for k in ks:
            gen_spec(q, eng, first, 48, k, dv, df=True)
        gen_spec(q, eng, first, 48, 0, dv, df=False)
    for nm in names:
        ids = prompts[nm][0]
        for dv in dvs:
            for label, k, df in [("mtp", 0, False)] + [(f"df{k_}", k_, True) for k_ in ks]:
                rows = []
                for r in range(a.reps):
                    out = gen_spec(q, eng, ids, a.n, k, dv, df=df)
                    st = stats_row(eng)
                    rows.append(dict(tok_s=(len(out) - 1) / st["ms_cycles"] * 1000.0 if st["ms_cycles"] else 0.0, completion=len(out), tok_per_round=st["tok_per_round"],
                                     ms_per_cycle=st["ms_per_cycle"], cycles=st["cycles"], begin_ms=st["begin_ms"]))
                med = sorted(rows, key=lambda x: x["tok_s"])[len(rows) // 2]
                res["rows"].append(dict(prompt=nm, drafter=label, dv=dv, **med, runs=[x["tok_s"] for x in rows]))
                print(f"[{nm}] dv={dv} {label}: {med['tok_s']:.1f} tok/s  tok/round {med['tok_per_round']:.2f}  {med['ms_per_cycle']:.2f} ms/cycle  completion {med['completion']}  begin {med['begin_ms']:.0f} ms  runs {[round(x['tok_s'], 1) for x in rows]}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


def do_profile(a, q, eng):
    """ms per cycle with stages of the drafter skipped (graph, k = 3; the skipped drafter proposes garbage, the verify is exact anyway): the cycle-time breakdown"""
    names = a.prompts.split(",")
    prompts = build_prompts(a.model, names)
    ids = prompts[names[0]][0]
    dv = int(a.dv.split(",")[0])
    k = int(a.k.split(",")[0])
    res = []
    for mask in [int(x) for x in a.masks.split(",")]:
        eng.df_set_skip(mask)
        gen_spec(q, eng, ids, 48, k, dv)
        ms = []
        for r in range(a.reps):
            gen_spec(q, eng, ids, a.n, k, dv)
            st = stats_row(eng)
            ms.append(st["ms_per_cycle"])
        res.append(dict(mask=mask, ms_per_cycle=statistics.median(ms), runs=ms))
        print(f"skip mask {mask:3d}: {statistics.median(ms):.3f} ms/cycle  runs {[round(x, 3) for x in ms]}", flush=True)
    eng.df_set_skip(0)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


def do_dump(a, q, eng):
    names = a.prompts.split(",")
    prompts = build_prompts(a.model, names)
    k = int(a.k.split(",")[0])
    os.makedirs(a.dump_dir, exist_ok=True)
    for nm in names:
        ids = prompts[nm][0]
        eng.df_set_dump(True)
        out = gen_spec(q, eng, ids, a.n, k, a.dv_first)
        rounds = eng.df_dump_take()
        eng.df_set_dump(False)
        arr = {}
        for i, r in enumerate(rounds[:a.max_rounds + 1]):
            for key, v in r.items():
                arr[f"r{i}_{key}"] = np.asarray(v)
        arr["n_rounds"] = np.array([min(len(rounds), a.max_rounds + 1)])
        arr["out"] = np.array(out)
        np.savez(os.path.join(a.dump_dir, f"{nm}.npz"), **arr)
        print(f"[{nm}] dumped {min(len(rounds), a.max_rounds + 1)} entries of {len(rounds)}, {len(out)} tokens", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "exact", "acc", "speed", "dump", "profile"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--prompts", default="strata128,chat1")
    ap.add_argument("--k", default="3")
    ap.add_argument("--dv", default="32768", help="draft head rows (0 = the whole lm_head); comma list for acc / speed / exact")
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-seq", type=int, default=9728)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump-dir", default="")
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--dv-first", type=int, default=0)
    ap.add_argument("--masks", default="0,1,2,4,8,16,32,15")
    a = ap.parse_args()
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    q, eng = mk(a)
    if a.mode == "smoke":
        a.dv = int(a.dv.split(",")[0])
        do_smoke(a, q, eng)
    elif a.mode == "exact":
        sys.exit(0 if do_exact(a, q, eng) else 1)
    elif a.mode == "acc":
        do_acc(a, q, eng)
    elif a.mode == "speed":
        do_speed(a, q, eng)
    elif a.mode == "profile":
        do_profile(a, q, eng)
    else:
        do_dump(a, q, eng)


if __name__ == "__main__":
    main()
