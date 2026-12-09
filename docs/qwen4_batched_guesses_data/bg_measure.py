#!/usr/bin/env python3
"""Batched-guesses measurements (docs/qwen4_batched_guesses.md), engine level, measurement seam build (DGXI_BG_K, DGXI_BG_IDLOG).

  cost  : ms per cycle and tokens per cycle for solo K = 1..7 and batched n = 2..4 sequences with K per sequence up to DGXI_BG_K (rows <= 8),
          greedy tokens checked against the solo auto-K reference; per-sequence acceptance per draft position.
  ids   : (run with DGXI_BG_IDLOG=file) solo K = 2 / 3 cycles of each prompt and batched 4 x 2 / 2 x 3 cycles; routed expert ids of every verify row.
  ctx   : batched cycle ms at long contexts (distinct stdlib code slices of NTOK tokens per sequence).
usage (container, cwd /src): bg_measure.py cost|ids|ctx --json FILE ..."""
import argparse
import glob
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_dflash"))
from q4m_spec_bench import STOP  # noqa: E402

DV = 32768
SAMP = dict(temperature=1.0, top_k=20, top_p=0.95)


def mk_engine(a):
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=a.arena_mib)
    print("draft order:", eng.set_draft_order("/src/server/draft_order_q4m.bin"), flush=True)
    eng.slots_init(4, a.slot_cap)
    return eng


def get_prompts(a, names):
    from a1_gates import get_prompts as gp
    return {n: v[0] for n, v in gp(a.model, names).items()}


def long_prompts(a, ntok, n):
    from server.model_select import make_tok, make_template
    tok = make_tok(a.model)
    tpl = make_template(a.model, tok)
    files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
    out = []
    start = 0
    for i in range(n):
        txt = ""
        j = start
        while len(txt) < ntok * 3.6 and j < len(files):
            try:
                txt += f"# ---- {os.path.basename(files[j])}\n" + open(files[j]).read() + "\n"
            except Exception:
                pass
            j += 1
        start = j
        ids = tok.encode(txt)[:ntok - 150]
        q = tok.decode(ids) + "\n\nQuestion: pick the most complex function in the code above, explain what it does step by step and propose a simpler version."
        out.append([int(x) for x in tpl.prompt_ids([{"role": "user", "content": q}], enable_thinking=False)])
    return out


def begin(eng, slot, ids, k, mode, seed, max_new):
    kw = dict(SAMP, seed=seed) if mode == "sampled" else {}
    return int(eng.spec_begin_slot(slot, np.array(ids, dtype=np.int64), k, 0.0, True, True, max_new, list(STOP), 1024, draft_vocab=DV, **kw))


def run_cfg(eng, prompts, nseq, kmax, mode, cycles, max_new, refs=None, seed0=100):
    """nseq == 1: solo cycles at fixed K = kmax; nseq >= 2: batched cycles with DGXI_BG_K = kmax."""
    os.environ["DGXI_BG_K"] = str(kmax)
    names = list(prompts)[:nseq]
    toks = {}
    for i, nm in enumerate(names):
        toks[nm] = [begin(eng, i, prompts[nm], kmax if nseq == 1 else 1, mode, seed0 + i, max_new)]
    st0 = {i: eng.spec_stats_slot(i) for i in range(nseq)}
    tb, ntok = [], 0
    live = True
    for c in range(cycles):
        t0 = time.perf_counter()
        if nseq == 1:
            outs = [eng.spec_cycle_slot(0)]
        else:
            outs = eng.spec_cycle_batch(list(range(nseq)))
        tb.append((time.perf_counter() - t0) * 1000.0)
        for nm, o in zip(names, outs):
            o = [int(x) for x in o]
            toks[nm] += o
            ntok += len(o)
        for i in range(nseq):
            if eng.spec_done_slot(i) or any(t in STOP for t in toks[names[i]][-8:]):
                live = False
        if not live:
            break
    st1 = {i: eng.spec_stats_slot(i) for i in range(nseq)}
    for i in range(nseq):
        eng.spec_end_slot(i)
    ncyc = len(tb)
    ms = sorted(tb[3:] if ncyc > 8 else tb)
    acc = []
    for i in range(nseq):
        a = [st1[i][f"acc{k}"] - st0[i][f"acc{k}"] for k in range(1, 4)]
        t = [st1[i][f"try{k}"] - st0[i][f"try{k}"] for k in range(1, 4)]
        acc.append(dict(acc=a, tries=t, rows=(st1[i]["rows"] - st0[i]["rows"]) / max(ncyc, 1)))
    eq = None
    if refs is not None and mode == "greedy":
        eq = all(toks[nm][:min(len(toks[nm]), len(refs[nm]))] == refs[nm][:min(len(toks[nm]), len(refs[nm]))] for nm in names)
    row = dict(mode=mode, nseq=nseq, kmax=kmax, cycles=ncyc, ms_p50=statistics.median(ms), ms_mean=statistics.mean(ms), tok_per_cycle=ntok / max(ncyc, 1),
               agg_tok_s=ntok / (sum(tb) / 1000.0), per_seq=acc, equal_solo=eq, names=names)
    a1 = sum(x["acc"][0] for x in acc) / max(1, sum(x["tries"][0] for x in acc))
    a2 = sum(x["acc"][1] for x in acc) / max(1, sum(x["tries"][1] for x in acc))
    a3 = sum(x["acc"][2] for x in acc) / max(1, sum(x["tries"][2] for x in acc))
    row["alpha"] = [a1, a2, a3]
    print(f"{mode:7s} n={nseq} K<={kmax} cyc={ncyc:3d} ms p50 {row['ms_p50']:6.2f} mean {row['ms_mean']:6.2f} tok/cyc {row['tok_per_cycle']:5.2f} "
          f"agg {row['agg_tok_s']:6.1f} rows/seq {[round(x['rows'], 2) for x in acc]} acc|try {a1:.3f} {a2:.3f} {a3:.3f} eq={eq}", flush=True)
    return row


def cost(a):
    eng = mk_engine(a)
    prompts = get_prompts(a, a.prompts.split(","))
    refs = None
    if "greedy" in a.modes:
        refs = {}
        for nm, ids in prompts.items():
            eng.slot_bind(0)
            refs[nm] = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), -1, 0.0, True, True, a.n, list(STOP), 1024, draft_vocab=DV)]
    res = dict(prompts={k: len(v) for k, v in prompts.items()}, rows=[])
    for rep in range(a.reps):
        for mode in a.modes.split(","):
            for k in [int(x) for x in a.solo_k.split(",") if x]:
                res["rows"].append(dict(run_cfg(eng, prompts, 1, k, mode, a.cycles, a.n, refs), rep=rep))
            for nseq, kmax in [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (4, 1)]:
                if nseq > len(prompts):
                    continue
                res["rows"].append(dict(run_cfg(eng, prompts, nseq, kmax, mode, a.cycles, a.n, refs), rep=rep))
            # rotate the prompt order so that solo / batch position effects average out
            prompts = dict(list(prompts.items())[1:] + list(prompts.items())[:1])
    res["batch_stats"] = eng.batch_stats()
    json.dump(res, open(a.json, "w"), indent=1)


def ids(a):
    assert os.environ.get("DGXI_BG_IDLOG")
    eng = mk_engine(a)
    prompts = get_prompts(a, a.prompts.split(","))
    log = []
    for mode in a.modes.split(","):
        for nm in prompts:  # solo K = 2 (T = 3) and K = 3 (T = 4) cycles of each prompt: one sequence at a time in slot 0
            for k in (2, 3):
                log.append(("solo", mode, nm, k))
                run_cfg(eng, {nm: prompts[nm]}, 1, k, mode, a.cycles, a.n)
        log.append(("batch", mode, "4x2"))
        run_cfg(eng, prompts, 4, 1, mode, a.cycles, a.n)
        log.append(("batch", mode, "2x3+"))
        run_cfg(eng, dict(list(prompts.items())[:2]), 2, 2, mode, a.cycles, a.n)
    json.dump(dict(log=log, prompts=list(prompts)), open(a.json, "w"), indent=1)


def ctx(a):
    eng = mk_engine(a)
    res = dict(rows=[])
    for ntok in [int(x) for x in a.ctx.split(",")]:
        lp = long_prompts(a, ntok, 4)
        prompts = {f"L{ntok}_{i}": p for i, p in enumerate(lp)}
        print("ctx", ntok, [len(p) for p in lp], flush=True)
        for mode in a.modes.split(","):
            for nseq, kmax in [(1, 2), (2, 1), (2, 2), (3, 2), (4, 1)]:
                r = run_cfg(eng, prompts, nseq, kmax, mode, a.cycles, a.n)
                r["ctx"] = ntok
                res["rows"].append(r)
        json.dump(res, open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cost", "ids", "ctx"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--prompts", default="agent,code2,chat1,strata128")
    ap.add_argument("--modes", default="greedy,sampled")
    ap.add_argument("--solo-k", default="1,2,3,4,5,6,7")
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--cycles", type=int, default=100)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--ctx", default="8000,32000,70000")
    ap.add_argument("--max-seq", type=int, default=12288)
    ap.add_argument("--slot-cap", type=int, default=12288)
    ap.add_argument("--arena-mib", type=int, default=3072)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    {"cost": cost, "ids": ids, "ctx": ctx}[a.what](a)


if __name__ == "__main__":
    main()
