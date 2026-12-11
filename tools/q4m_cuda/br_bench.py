#!/usr/bin/env python3
"""BR engine-level cost / throughput: batched cycles of n = 2..4 sequences (the prompts rotated), greedy and sampled, ms per cycle, tokens per cycle, aggregate tok/s, rows per
sequence. Run once per DGXI_BATCH_ROWS setting (the flag is read once per process). container, cwd /src."""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (ROOT, HERE, os.path.join(ROOT, "tools", "bench"), os.path.join(ROOT, "tools", "q4m_dflash")):
    sys.path.insert(0, p)
from q4m_spec_bench import STOP  # noqa: E402

SAMP = dict(temperature=1.0, top_k=20, top_p=0.95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--prompts", default="strata128,bench128,chat1,code2")
    ap.add_argument("--modes", default="sampled,greedy")
    ap.add_argument("--ns", default="2,3,4")
    ap.add_argument("--cycles", type=int, default=120)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--max-seq", type=int, default=9728)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import _dgxi_q4m as q
    from a1_gates import get_prompts
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    if a.dv_order:
        eng.set_draft_order(a.dv_order)
    if hasattr(q, "set_q_draft_default"):
        q.set_q_draft_default(False)
    eng.slots_init(4, a.max_seq)
    pr = {n: v[0] for n, v in get_prompts(a.model, a.prompts.split(",")).items()}
    names0 = list(pr)
    rows = []
    t0 = time.time()
    for rep in range(a.reps):
        for mode in a.modes.split(","):
            for n in [int(x) for x in a.ns.split(",")]:
                names = names0[rep % len(names0):] + names0[:rep % len(names0)]
                names = names[:n]
                for i, nm in enumerate(names):
                    kw = dict(SAMP, seed=100 + 13 * i + rep) if mode == "sampled" else {}
                    eng.spec_begin_slot(i, np.array(pr[nm], dtype=np.int64), -1, 0.0, True, True, 4000, list(STOP), 1024, **kw)
                st0 = eng.batch_stats()
                tb, ntok = [], 0
                for c in range(a.cycles):
                    t = time.perf_counter()
                    outs = eng.spec_cycle_batch(list(range(n)))
                    tb.append((time.perf_counter() - t) * 1000.0)
                    ntok += sum(len(o) for o in outs)
                    if any(eng.spec_done_slot(i) for i in range(n)):
                        break
                st1 = eng.batch_stats()
                for i in range(n):
                    eng.spec_end_slot(i)
                ms = sorted(tb[8:])
                r = dict(rep=rep, mode=mode, n=n, names=names, cycles=len(tb), ms_p50=statistics.median(ms), ms_mean=statistics.mean(ms), tok_per_cycle=ntok / len(tb),
                         agg=ntok / (sum(tb) / 1000.0), rows_per_cycle=(st1["rows"] - st0["rows"]) / max(1, st1["cycles"] - st0["cycles"]),
                         br={k: st1[k] - st0[k] for k in st1 if k.startswith("br_") and k not in ("br_on", "br_patterns")})
                rows.append(r)
                print(f"{mode:7s} n={n} rep{rep} cyc={len(tb)} ms p50 {r['ms_p50']:.2f} mean {r['ms_mean']:.2f} tok/cyc {r['tok_per_cycle']:.2f} agg {r['agg']:.1f} rows/cyc {r['rows_per_cycle']:.2f} "
                      f"T2..6 {[int(r['br'].get('br_T%d' % t, 0)) for t in range(2, 7)]} R9+ {sum(int(r['br'].get('br_R%d' % t, 0)) for t in range(9, 17))} pld_seq {int(r['br'].get('br_pld_seq', 0))} ({time.time() - t0:.0f}s)", flush=True)
    st = eng.batch_stats()
    print("batch stats", {k: v for k, v in st.items() if k.startswith("br_") or k in ("graphs", "captured", "warm_ms")}, flush=True)
    if a.json:
        json.dump(dict(rows=rows, stats=st, env={k: v for k, v in os.environ.items() if k.startswith("DGXI_")}), open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
