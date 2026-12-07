#!/usr/bin/env python3
"""A2 gates (docs/qwen4_adaptive_plan.md stage A2): adaptive DFlash verify width, greedy. Engine module _dgxi_q4m, inside a GPU window (a2_w.sh).

  exact  greedy output of spec_generate with the adaptive width (k = 0) == non-speculative generate_fast, bitwise, per prompt: policy as configured by the env of the
         process (DGXI_DF_ADAPT / DGXI_DF_KMAX / DGXI_DF_TAU), the policy with every verify width pinned (df_force_t, T = 2..kq + 1: each width the policy can choose),
         graph and eager, draft head 65536 and the full head. Also checks that the adaptive mode really engaged (rows per cycle differ from the fixed 4 / the pinned T).
  speed  paired, same build, same process: fixed k = 3 (explicit k) against the adaptive width (k = 0), interleaved per repetition, median of --reps, per prompt
         and as the mean of per-prompt gains (Strata protocol) and pooled; tok/s = (completion - 1) / cycle time (as S2 / A1; prefill not included).

usage: a2_gates.py {exact,speed} --prompts a,b --dv-order FILE [--out FILE]"""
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
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_cuda"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
from a1_gates import STOP, get_prompts, mk, sstats  # noqa: E402
from s2_gates import gen_fast, gen_spec  # noqa: E402

ALL13 = ["strata128", "bench128", "chat1", "code2", "strata8k", "l8k", "p0", "p1", "p2", "p3", "p4", "agent", "l14k"]


def warm(q, eng, ids, dv, kq):
    """capture every graph of the adaptive keys (T = 2..kq + 1) and of the fixed k = 3 key"""
    gen_spec(q, eng, ids, 16, 3, dv)
    for T in range(2, kq + 2):
        eng.df_force_t(T)
        gen_spec(q, eng, ids, 12, 0, dv)
    eng.df_force_t(0)
    gen_spec(q, eng, ids, 24, 0, dv)


def do_exact(a, q, eng):
    kq = int(eng.df_adapt_kq())
    names = a.prompts.split(",")
    prompts = get_prompts(a.model, names)
    print(f"adaptive kq = {kq} env ADAPT={os.environ.get('DGXI_DF_ADAPT')} KMAX={os.environ.get('DGXI_DF_KMAX')} TAU={os.environ.get('DGXI_DF_TAU')}", flush=True)
    forced = [t for t in (int(x) for x in a.force_t.split(",") if x) if 2 <= t <= kq + 1] if kq else []
    dvs = [int(x) for x in a.dv.split(",")]
    rows, bad = [], 0
    for nm in names:
        ids = prompts[nm][0]
        ref = gen_fast(eng, ids, a.n, STOP)
        for dv in dvs:
            cfgs = [("adaptive", 0, True, 0)] + ([("adaptive", 0, False, 0)] if dv == dvs[0] else []) + [(f"T{T}", 0, True, T) for T in forced if dv == dvs[0]]
            for lab, k, graph, T in cfgs:
                eng.df_force_t(T)
                try:
                    out = gen_spec(q, eng, ids, a.n, k, dv, graph)
                finally:
                    eng.df_force_t(0)
                st = eng.spec_stats()
                rpc = st["rows"] / max(st["cycles"], 1)
                ok = out == ref
                engaged = (not kq) or (T and abs(rpc - T) < 1e-9) or (not T and abs(rpc - 4.0) > 1e-9)
                bad += (not ok)
                rows.append(dict(prompt=nm, cfg=lab, dv=dv, graph=graph, ok=ok, n=len(out), rows_per_cycle=rpc, tok_per_round=st["tok_per_cycle"], engaged=bool(engaged), kq=kq))
                print(f"[{nm}] {lab} dv={dv} {'graph' if graph else 'eager'}: {'OK' if ok else 'MISMATCH'} ({len(out)} tokens, {st['tok_per_cycle']:.2f} tok/round, {rpc:.2f} rows/cycle"
                      f"{'' if engaged else ', NOT ENGAGED'})", flush=True)
                if not ok:
                    i = next((j for j in range(min(len(out), len(ref))) if out[j] != ref[j]), min(len(out), len(ref)))
                    print("   first difference at token", i, flush=True)
    print(f"==== exactness: {len(rows) - bad}/{len(rows)} sequences identical; engaged in {sum(r['engaged'] for r in rows)}/{len(rows)}", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    return bad == 0


def pm(x):
    return f"{x:+.1f} %"


def do_speed(a, q, eng):
    kq = int(eng.df_adapt_kq())
    names = a.prompts.split(",")
    prompts = get_prompts(a.model, names)
    dv = int(a.dv.split(",")[0])
    warm(q, eng, prompts[names[0]][0], dv, kq)
    res = []
    for nm in names:
        ids = prompts[nm][0]
        runs = dict(fixed=[], adapt=[])
        for r in range(a.reps):
            for lab, k in (("fixed", 3), ("adapt", 0)) if r % 2 == 0 else (("adapt", 0), ("fixed", 3)):
                out = gen_spec(q, eng, ids, a.n, k, dv)
                st = eng.spec_stats()
                ss = sstats(eng)
                runs[lab].append(dict(tok_s=(len(out) - 1) / st["ms_cycles"] * 1000.0, tok_per_round=ss["tok_per_round"], rows=st["rows"] / max(st["cycles"], 1),
                                      ms_per_cycle=ss["ms_per_cycle"], n=len(out), cycles=st["cycles"]))
        med = {lab: sorted(v, key=lambda x: x["tok_s"])[len(v) // 2] for lab, v in runs.items()}
        gain = 100.0 * (med["adapt"]["tok_s"] / med["fixed"]["tok_s"] - 1.0)
        pg = [100.0 * (b["tok_s"] / a_["tok_s"] - 1.0) for a_, b in zip(runs["fixed"], runs["adapt"])]
        res.append(dict(prompt=nm, fixed=med["fixed"], adapt=med["adapt"], gain=gain, pair_gains=pg, runs={k: [x["tok_s"] for x in v] for k, v in runs.items()}))
        print(f"[{nm}] fixed3 {med['fixed']['tok_s']:.1f} tok/s ({med['fixed']['tok_per_round']:.2f} tok/round, {med['fixed']['ms_per_cycle']:.2f} ms/cyc)   adaptive {med['adapt']['tok_s']:.1f} "
              f"({med['adapt']['tok_per_round']:.2f} tok/round, {med['adapt']['rows']:.2f} rows, {med['adapt']['ms_per_cycle']:.2f} ms/cyc)   gain {pm(gain)}  pairs {[round(x, 1) for x in pg]}", flush=True)
    g = [r["gain"] for r in res]
    print(f"==== adaptive vs fixed k = 3 (kq {kq}): mean of per-prompt gains {pm(statistics.mean(g))}, min {pm(min(g))}, max {pm(max(g))}", flush=True)
    for grp, ns in (("strata6", ["strata128", "bench128", "chat1", "code2", "strata8k", "l8k"]), ("p-set", ["p0", "p1", "p2", "p3", "p4"]), ("code+long", ["code2", "l8k", "l14k", "strata8k"]),
                    ("strata128+8k", ["strata128", "strata8k"])):
        gg = [r["gain"] for r in res if r["prompt"] in ns]
        if gg:
            print(f"   {grp}: mean gain {pm(statistics.mean(gg))} over {len(gg)} prompts", flush=True)
    if a.out:
        json.dump(dict(kq=kq, rows=res, env={k: v for k, v in os.environ.items() if k.startswith("DGXI_DF")}), open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["exact", "speed"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--prompts", default=",".join(ALL13))
    ap.add_argument("--dv", default="65536")
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--force-t", default="2,3,4,5,6,7,8")
    ap.add_argument("--max-seq", type=int, default=16384)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    q, eng = mk(a)
    q.set_dflash_default(True)  # df_adapt_kq() reports 0 unless DFlash is the default drafter
    ok = do_exact(a, q, eng) if a.mode == "exact" else do_speed(a, q, eng)
    sys.exit(0 if ok in (None, True) else 1)


if __name__ == "__main__":
    main()
