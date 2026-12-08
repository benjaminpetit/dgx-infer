#!/usr/bin/env python3
"""MTP A/B engine bench (MTP drafter only, no DFlash): greedy and sampled (T 1.0, top_p .95, top_k 20), auto-K (k = 0) and/or fixed K, draft order file,
per prompt median of --reps: tok/s, tok per cycle, acceptance per position (acc1..acc7 = P(at least i proposals accepted) per cycle, spec_stats), rows/cycle.
usage: q4m_mtp_ab_bench.py --model /model --prompts strata128,chat1,code2,strata8k --mode greedy,sampled --k 0 --dv 32768 --reps 5 --dv-order FILE --out FILE"""
import argparse
import json
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_dflash"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
from a1_gates import get_prompts  # noqa: E402
from q4m_spec_bench import STOP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--prompts", default="strata128,chat1,code2,strata8k")
    ap.add_argument("--mode", default="greedy,sampled")
    ap.add_argument("--k", default="0")
    ap.add_argument("--dv", default="32768")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-seq", type=int, default=16384)
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    assert os.environ.get("DGXI_SPEC_DRAFTER", "mtp") == "mtp"
    import _dgxi_q4m as q
    prompts = get_prompts(a.model, a.prompts.split(","))
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    if a.dv_order:
        print("draft order:", eng.set_draft_order(a.dv_order), "ids", flush=True)
    ks = [int(x) for x in a.k.split(",")]
    dvs = [int(x) for x in a.dv.split(",")]
    modes = a.mode.split(",")
    res = dict(tag=a.tag, model=a.model, n=a.n, reps=a.reps, rows=[])

    def one(ids, k, dv, mode, seed):
        sm = (1.0, 20, 0.95, 0.0, 1.0, 0.0, 0.0, seed)
        args = (np.array(ids, dtype=np.int64), k, 0.0, True, True, a.n, list(STOP), 1024) + (sm if mode == "sampled" else ()) + (dv,)
        out = [int(x) for x in eng.spec_generate(*args)] if mode == "sampled" else \
            [int(x) for x in eng.spec_generate(*args[:-1], draft_vocab=dv)]
        st = eng.spec_stats()
        c = max(st["cycles"], 1)
        return dict(tok_s=(len(out) - 1) / st["ms_cycles"] * 1000.0, tok_per_cycle=st["tok_per_cycle"], rows=st["rows"] / c, cycles=st["cycles"], n=len(out),
                    ms_per_cycle=st["ms_cycles"] / c, acc=[st[f"acc{i}"] / c for i in range(1, 8)], df=st.get("df", 0.0))

    first = next(iter(prompts.values()))[0]
    for mode in modes:  # warm-up: graphs for every width
        for k in ks:
            for dv in dvs:
                for r in range(2):
                    one(first, k, dv, mode, 1)
    for nm, (ids, kind) in prompts.items():
        for mode in modes:
            for k in ks:
                for dv in dvs:
                    runs = [one(ids, k, dv, mode, 100 + r) for r in range(a.reps)]
                    med = sorted(runs, key=lambda x: x["tok_s"])[len(runs) // 2]
                    pooled_tpc = sum(x["n"] - 1 for x in runs) / max(sum(x["cycles"] for x in runs), 1)
                    row = dict(prompt=nm, mode=mode, k=k, dv=dv, P=len(ids), **med, pooled_tok_per_cycle=pooled_tpc, runs=[x["tok_s"] for x in runs])
                    res["rows"].append(row)
                    print(f"[{a.tag}] {nm:9s} {mode:7s} K={'auto' if k <= 0 else k} dv={dv}: {med['tok_s']:.1f} tok/s  tok/cyc {med['tok_per_cycle']:.2f} "
                          f"(pooled {pooled_tpc:.2f})  acc1-3 {med['acc'][0]:.3f} {med['acc'][1]:.3f} {med['acc'][2]:.3f}  rows/cyc {med['rows']:.2f}  ms/cyc {med['ms_per_cycle']:.1f}  "
                          f"runs {[round(x['tok_s'], 1) for x in runs]}", flush=True)
                    if a.out:
                        json.dump(res, open(a.out, "w"), indent=1)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
