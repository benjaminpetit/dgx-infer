#!/usr/bin/env python3
"""Q5 gates of the MTP speculative decoding (csrc/engine_q4m/spec*.cu / spec.cpp, module _dgxi_q4m). Limits are written here before the first measurement
and are not changed afterwards:
  rows     verify rows T = 2..8 bitwise == the T = 1 fast step per row (logits, every row), eager / graph / graph + PDL, three prompts; and the
           partial-accept check: every (T, c) with c = 1..T committed rows (35 pairs per prompt and KV format): the logits of 4 teacher-forced
           T = 1 steps after the commit equal (bitwise) the same steps after c plain T = 1 steps (GDN conv + recurrent state, PLE history, KV)
  greedy   generate_spec == generate_fast, bitwise (the whole token sequence), K = 1..7 and auto (k = 0), eager and graph, prompts p0..p4
  mtp      the fast drafter rows against the reference drafter (mtp_forward) on the same inputs: sample-hidden rr <= 1e-2 and draft argmax
           agreement >= 98 % (the Q2 drafter gate)
usage: q4m_spec_gates.py --model DIR --golden goldens/q4m/cutlass_a --out FILE --mode rows,greedy,mtp [--kv-fp8]"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def f32(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def begin_state(eng, ids, chunk=1024):
    eng.reset()
    eng.mtp_reset()
    h = x4 = None
    n = len(ids)
    for c0 in range(0, n, chunk):
        sub = np.array(ids[c0:c0 + chunk], dtype=np.int64)
        h, x4 = eng.prefill(sub, -1, chunk, 1)
    return int(eng.argmax_logits(h[-1:])[0])


def gen_fast(eng, ids, n, graph, pdl=False):
    tok0 = begin_state(eng, ids)
    eng.set_pdl(pdl)
    eng.fast_begin(pdl)
    out = [tok0]
    if n > 1:
        out += [int(x) for x in eng.fast_generate(tok0, n - 1, graph)]
    return out


def rows_gate(eng, golds, kv_fp8, res, n_cont=4):
    for pname, g in golds.items():
        ids = g["input_ids"]
        seq = gen_fast(eng, ids, 24, False)  # tok0 + 23 greedy tokens: the true continuation
        for variant in ("true", "wrong"):
            toks_all = list(seq)
            if variant == "wrong":  # drafts that the target will reject
                rng = np.random.default_rng(7)
                toks_all = [seq[0]] + [int(x) for x in rng.integers(1000, 200000, size=len(seq) - 1)]
            tok0 = begin_state(eng, ids)
            assert tok0 == seq[0]
            eng.fast_begin(False)
            eng.snapshot()
            for T in range(2, 9):
                toks = toks_all[:T]
                eng.restore(-1)
                eng.fast_begin(False)
                base = []
                for t in toks:
                    _, lg = eng.fast_step(int(t), False, True)
                    base.append(np.array(lg))
                for name, graph, pdl in (("eager", False, False), ("graph", True, False), ("graph_pdl", True, True)):
                    eng.restore(-1)
                    eng.fast_begin(False)
                    lg, am, c, x4 = eng.spec_test_verify([int(t) for t in toks], 0, graph, pdl)
                    eq = [bool(np.array_equal(lg[t], base[t])) for t in range(T)]
                    res.append(dict(name=f"rows.{pname}.{variant}.T{T}.{name}.logits_bitwise", ok=all(eq), per_row=eq, committed=int(c)))
                # partial accepts: every c = 1..T
                for c in range(1, T + 1):
                    cont = [int(t) for t in seq[c:c + n_cont]]
                    while len(cont) < n_cont:
                        cont.append(int(seq[-1]))
                    eng.restore(-1)
                    eng.fast_begin(False)
                    for t in toks[:c]:
                        eng.fast_step(int(t), False, False)
                    ref = [np.array(eng.fast_step(t, False, True)[1]) for t in cont]
                    eng.restore(-1)
                    eng.fast_begin(False)
                    lg, am, cc, x4 = eng.spec_test_verify([int(t) for t in toks], c, True, False)
                    got = [np.array(eng.fast_step(t, False, True)[1]) for t in cont]
                    eq = [bool(np.array_equal(a, b)) for a, b in zip(ref, got)]
                    res.append(dict(name=f"partial.{pname}.{variant}.T{T}.c{c}", ok=bool(all(eq) and cc == c), committed=int(cc), per_step=eq))
            print(f"rows {pname} {variant} done  fails so far: {sum(1 for r in res if not r['ok'])}", flush=True)


def greedy_gate(eng, golds, n, ks, res, dvs=(65536,)):
    for pname, g in golds.items():
        ids = g["input_ids"]
        want = {}
        for graph in (False, True):
            want[graph] = gen_fast(eng, ids, n, graph)
        res.append(dict(name=f"greedy.{pname}.fast_graph_vs_eager", ok=want[True] == want[False]))
        ref = want[True]
        for k, dv in [(k, dv) for dv in dvs for k in ks if dv == dvs[0] or k in (3, 0)]:
            for graph in (False, True):
                t0 = time.time()
                out = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, graph, graph, n, [], 1024, draft_vocab=dv)]
                st = eng.spec_stats()
                ok = out == ref
                first = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None)
                res.append(dict(name=f"greedy.{pname}.k{k}.dv{dv}.{'graph' if graph else 'eager'}", ok=bool(ok), n=len(out), first_diff=first,
                                tok_per_cycle=st.get("tok_per_cycle"), alpha1=st.get("alpha1"), cycles=st.get("cycles"), sec=time.time() - t0))
                print(res[-1], flush=True)


def mtp_gate(eng, golds, res, rows=200):
    for pname, g in golds.items():
        ids = np.array(g["input_ids"][:rows + 1], dtype=np.int64)
        begin_state(eng, g["input_ids"][:rows + 1])
        n = len(ids) - 1
        hh, x4 = eng.prefill(ids[:n], 0, 1024, n) if False else (None, None)
        eng.reset()
        eng.mtp_reset()
        h, x4 = eng.prefill(ids[:n], -1, 1024, n)
        mids = ids[1:n + 1]
        eng.mtp_reset()
        s_ref, x2_ref = eng.mtp_forward(mids, x4.reshape(-1), 0)
        eng.mtp_reset()
        s_fast, x2_fast = [], []
        for c0 in range(0, n, 8):
            m = min(8, n - c0)
            s_, x_ = eng.spec_test_mtp([int(t) for t in mids[c0:c0 + m]], x4[c0:c0 + m].reshape(-1), c0)
            s_fast.append(s_)
            x2_fast.append(x_)
        s_fast = np.concatenate(s_fast)
        x2_fast = np.concatenate(x2_fast)
        a, b = f32(s_fast).astype(np.float64), f32(s_ref).astype(np.float64)
        rr = float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b * b)))
        da = eng.argmax_logits(s_fast.reshape(-1))
        db = eng.argmax_logits(s_ref.reshape(-1))
        agree = float(np.mean(np.array(da) == np.array(db)))
        x2a, x2b = f32(x2_fast).astype(np.float64), f32(x2_ref).astype(np.float64)
        rr2 = float(np.sqrt(np.mean((x2a - x2b) ** 2)) / np.sqrt(np.mean(x2b * x2b)))
        res.append(dict(name=f"mtp.{pname}", ok=bool(rr <= 1e-2 and agree >= 0.98), sample_rr=rr, state_rr=rr2, draft_agreement=agree, rows=int(n)))
        print(res[-1], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="rows,greedy,mtp")
    ap.add_argument("--prompts", default="p0,p1,p2,p3,p4")
    ap.add_argument("--rows-prompts", default="p0,p2,p3")
    ap.add_argument("--k", default="1,2,3,4,5,6,7,0")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--dv", default="65536,0", help="draft vocabularies: every K for the first, only K = 3 and auto for the others")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--max-seq", type=int, default=4096)
    a = ap.parse_args()
    import _dgxi_q4m as q
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    eng = q.Engine(a.model, max_seq=a.max_seq, kv_fp8=a.kv_fp8, arena_mib=6144)
    if os.environ.get("DGXI_DV_ORDER"):  # speed hunt: run the gate with the ordered draft vocabulary
        print("draft order:", eng.set_draft_order(os.environ["DGXI_DV_ORDER"]), "ids", flush=True)
    golds = {p: json.load(open(os.path.join(a.golden, p, "tokens.json"))) for p in a.prompts.split(",")}
    res = []
    modes = a.mode.split(",")
    if "rows" in modes:
        rg = {p: golds[p] for p in a.rows_prompts.split(",") if p in golds}
        rows_gate(eng, rg, a.kv_fp8, res)
        json.dump(res, open(a.out, "w"), indent=1)
    if "mtp" in modes:
        mtp_gate(eng, {p: golds[p] for p in ("p2", "p3") if p in golds}, res)
        json.dump(res, open(a.out, "w"), indent=1)
    if "greedy" in modes:
        greedy_gate(eng, golds, a.n, [int(x) for x in a.k.split(",")], res, tuple(int(x) for x in a.dv.split(",")))
        json.dump(res, open(a.out, "w"), indent=1)
    fails = [r for r in res if not r["ok"]]
    print(f"{len(res)} checks, {len(fails)} failed", flush=True)
    for r in fails[:40]:
        print("FAIL", json.dumps(r)[:300], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
