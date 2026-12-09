#!/usr/bin/env python3
"""QB end-to-end exactness: 4 sequences of different contexts (default 2K / 30K / 63K / 130K) with different max_new (so the batch shrinks 4 -> 3 -> 2 -> solo) run through
batched cycles with the one-pass batched select OFF and ON (Engine.set_qsa_onepass_b): the committed token streams must be identical (greedy and sampled with the same
seeds), and the greedy streams must equal the solo greedy stream of the same prompt (spec_generate, one sequence). Prints one line per check; exit 1 on any mismatch.
usage (container, cwd /src): qb_exact.py --ctx 2000,30000,63000,130000 [--modes greedy,sampled] [--no-solo]"""
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(ROOT, "tools", "bench"), os.path.join(ROOT, "tools", "q4m_dflash")):
    sys.path.insert(0, p)
from q4m_spec_bench import STOP  # noqa: E402
from qb_bench import long_prompts  # noqa: E402

DV = 32768
SAMP = dict(temperature=1.0, top_k=20, top_p=0.95)


def run(eng, prompts, max_new, mode, arm, seed0=7):
    eng.set_qsa_onepass_b(bool(arm))
    n = len(prompts)
    toks = []
    for i, ids in enumerate(prompts):
        kw = dict(SAMP, seed=seed0 + i) if mode == "sampled" else {}
        toks.append([int(eng.spec_begin_slot(i, np.array(ids, dtype=np.int64), 1, 0.0, True, True, max_new[i], list(STOP), 1024, draft_vocab=DV, **kw))])
    sizes = []
    while True:
        act = [i for i in range(n) if not eng.spec_done_slot(i) and not any(t in STOP for t in toks[i][-8:])]
        if not act:
            break
        sizes.append(len(act))
        outs = eng.spec_cycle_batch(act) if len(act) > 1 else [eng.spec_cycle_slot(act[0])]
        for i, o in zip(act, outs):
            toks[i] += [int(x) for x in o]
    for i in range(n):
        eng.spec_end_slot(i)
    return toks, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ctx", default="2000,30000,63000,130000")
    ap.add_argument("--modes", default="greedy,sampled")
    ap.add_argument("--new", default="60,120,180,240")
    ap.add_argument("--max-seq", type=int, default=131072 + 4096)
    ap.add_argument("--arena-mib", type=int, default=3072)
    ap.add_argument("--no-solo", action="store_true")
    a = ap.parse_args()
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=a.arena_mib)
    eng.set_draft_order("/src/server/draft_order_q4m.bin")
    eng.slots_init(4, a.max_seq)
    ctxs = [int(x) for x in a.ctx.split(",")]
    new = [int(x) for x in a.new.split(",")]
    prompts = [long_prompts(a.model, c, 1, skip=3 * i)[0] for i, c in enumerate(ctxs)]
    print("prompt lens", [len(p) for p in prompts], flush=True)
    bad = 0
    for mode in a.modes.split(","):
        t0 = time.time()
        off, s0 = run(eng, prompts, new, mode, 0)
        on, s1 = run(eng, prompts, new, mode, 1)
        ok = off == on and s0 == s1
        bad += not ok
        print(f"{mode}: OFF == ON streams {ok} (tokens {[len(t) for t in on]}, batch sizes {s1[:6]}.. {len(s1)} cycles; {time.time()-t0:.0f}s)", flush=True)
        if mode == "greedy" and not a.no_solo:
            for i, ids in enumerate(prompts):
                eng.slot_bind(0)
                ref = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), -1, 0.0, True, True, new[i], list(STOP), 1024, draft_vocab=DV)]
                m = min(len(ref), len(on[i]))
                same = ref[:m] == on[i][:m] and m >= min(new[i], 32)
                bad += not same
                print(f"  seq {i} ctx {len(ids)}: ON batched == solo greedy over {m} tokens: {same}", flush=True)
    print("QB exact:", "FAIL" if bad else "OK", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
