#!/usr/bin/env python3
"""Q8 gates of the fast drafter (MTP) prefill (csrc/engine_q4m/pf_q4m_mtp.cpp, module _dgxi_q4m). Limits are written here before the first measurement and are
not changed afterwards:
  state    drafter state after spec_begin with the fast prefill vs the reference path (Engine.set_mtp_prefill_fast(False), the Q5 mtp_forward chunks) on the
           same engine: K, V and raw indexer keys of the MTP layer over the P - 1 prompt rows, the sample hidden of the last prompt row and the draft logits
           of that row. Declared limits: per tensor rr (rms difference / rms reference) <= 1e-2 (the Q5 G4 limit for the drafter), logits rr <= 1e-2,
           first draft (argmax over the draft vocabulary 65536) equal, first generated token equal. Bitwise fractions are recorded.
  chunk    chunk invariance, bitwise: the fast drafter state for chunk 512 / 1024 / 2048 (l8k prompt) is identical
  greedy   generate_spec == generate_fast, bitwise, p0..p4, K = 3 and auto, with the fast drafter prefill (and with the reference one)
usage: q4m_mtp_pf_check.py --model DIR --golden goldens/q4m/cutlass_a --long goldens/q4m/long --out FILE --mode state,chunk,greedy"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DV = 65536


def f32(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def rr(a, b):
    a = f32(a).astype(np.float64).reshape(-1)
    b = f32(b).astype(np.float64).reshape(-1)
    den = np.sqrt(np.mean(b * b))
    return float(np.sqrt(np.mean((a - b) ** 2)) / den) if den > 0 else float(np.max(np.abs(a - b)))


def maxrel(a, b):
    a = f32(a).astype(np.float64).reshape(-1)
    b = f32(b).astype(np.float64).reshape(-1)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-30))


def begin(eng, ids, fast, chunk=1024, max_new=4):
    eng.set_mtp_prefill_fast(fast)
    tok0 = eng.spec_begin(np.array(ids, dtype=np.int64), 2, 0.0, True, True, max_new, [], chunk, draft_vocab=DV)
    n = len(ids) - 1
    st = dict(tok0=int(tok0), K=eng.mtp_state_rows(0, n), V=eng.mtp_state_rows(1, n), R=eng.mtp_state_rows(2, n), smp=eng.mtp_last_sample(),
              info=eng.mtp_pf_info())
    lg = eng.logits(st["smp"].reshape(1, -1))
    st["lg"] = np.asarray(lg).reshape(-1)
    return st


def state_gate(eng, prompts, res):
    for name, ids in prompts.items():
        ref = begin(eng, ids, False)
        fast = begin(eng, ids, True)
        row = dict(name=f"state.{name}", P=len(ids), tok0_equal=ref["tok0"] == fast["tok0"])
        for k in ("K", "V", "R"):
            row[k + "_rr"] = rr(fast[k], ref[k])
            row[k + "_maxrel"] = maxrel(fast[k], ref[k])
            row[k + "_bitwise_frac"] = float(np.mean(fast[k] == ref[k]))
        row["smp_rr"] = rr(fast["smp"], ref["smp"])
        row["smp_bitwise_frac"] = float(np.mean(fast["smp"] == ref["smp"]))
        row["logits_rr"] = rr(fast["lg"], ref["lg"])
        row["logits_bitwise_frac"] = float(np.mean(fast["lg"] == ref["lg"]))
        row["draft_equal"] = int(np.argmax(f32(fast["lg"])[:DV])) == int(np.argmax(f32(ref["lg"])[:DV]))
        row["ms_main_host"] = fast["info"]["ms_main_host"]
        row["ms_mtp_fast_gpu"] = fast["info"]["ms_mtp_gpu"]
        row["ms_mtp_ref_host"] = ref["info"]["ms_mtp_host"]
        row["fast_flag"] = (fast["info"]["fast"], ref["info"]["fast"])
        row["ok"] = bool(row["tok0_equal"] and row["draft_equal"] and max(row["K_rr"], row["V_rr"], row["R_rr"], row["smp_rr"], row["logits_rr"]) <= 1e-2
                         and fast["info"]["fast"] == 1.0 and ref["info"]["fast"] == 0.0)
        res.append(row)
        print(json.dumps(row), flush=True)


def chunk_gate(eng, ids, res, name):
    base = None
    for ch in (1024, 512, 2048, 4096):
        st = begin(eng, ids, True, chunk=ch)
        if base is None:
            base = st
            continue
        ok = all(np.array_equal(st[k], base[k]) for k in ("K", "V", "R", "smp")) and st["tok0"] == base["tok0"]
        res.append(dict(name=f"chunk.{name}.{ch}_vs_1024", ok=bool(ok), P=len(ids)))
        print(res[-1], flush=True)


def gen_fast(eng, ids, n, graph=True):
    eng.reset()
    eng.mtp_reset()
    h = None
    for c0 in range(0, len(ids), 1024):
        h, _ = eng.prefill(np.array(ids[c0:c0 + 1024], dtype=np.int64), -1, 1024, 1)
    tok0 = int(eng.argmax_logits(h[-1:])[0])
    eng.set_pdl(True)
    eng.fast_begin(True)
    return [tok0] + [int(x) for x in eng.fast_generate(tok0, n - 1, graph)]


def greedy_gate(eng, golds, n, res):
    for pname, ids in golds.items():
        ref = gen_fast(eng, ids, n)
        for fast in (True, False):
            eng.set_mtp_prefill_fast(fast)
            for k in (3, 0):
                out = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), k, 0.0, True, True, n, [], 1024, draft_vocab=DV)]
                st = eng.spec_stats()
                res.append(dict(name=f"greedy.{pname}.k{k}.{'fast' if fast else 'ref'}", ok=out == ref, n=len(out), alpha1=st.get("alpha1"),
                                tok_per_cycle=st.get("tok_per_cycle")))
                print(res[-1], flush=True)
    eng.set_mtp_prefill_fast(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--golden", default="/goldens/q4m/cutlass_a")
    ap.add_argument("--long", default="/goldens/q4m/long")
    ap.add_argument("--src", default="l128k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="state,chunk,greedy")
    ap.add_argument("--lens", default="2053,8203,16411", help="prompt lengths (prefixes of the long prompt) for the state gate")
    ap.add_argument("--max-seq", type=int, default=17000)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--kv-fp8", action="store_true")
    a = ap.parse_args()
    import _dgxi_q4m as q
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    eng = q.Engine(a.model, max_seq=a.max_seq, kv_fp8=a.kv_fp8, arena_mib=6144)
    golds = {p: [int(x) for x in json.load(open(os.path.join(a.golden, p, "tokens.json")))["input_ids"]] for p in ("p0", "p1", "p2", "p3", "p4")}
    src = [int(x) for x in json.load(open(os.path.join(a.long, a.src, "tokens.json")))["input_ids"]]
    res = []
    modes = a.mode.split(",")
    if "state" in modes:
        pr = dict(golds)
        for n in [int(x) for x in a.lens.split(",")]:
            pr[f"long{n}"] = src[:n]
        state_gate(eng, pr, res)
        json.dump(res, open(a.out, "w"), indent=1)
    if "chunk" in modes:
        chunk_gate(eng, src[:8203], res, "long8203")
        chunk_gate(eng, golds["p3"], res, "p3")
        json.dump(res, open(a.out, "w"), indent=1)
    if "greedy" in modes:
        greedy_gate(eng, golds, a.n, res)
        json.dump(res, open(a.out, "w"), indent=1)
    fails = [r for r in res if not r["ok"]]
    print(f"{len(res)} checks, {len(fails)} failed", flush=True)
    for r in fails[:40]:
        print("FAIL", json.dumps(r)[:400], flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
