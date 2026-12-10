#!/usr/bin/env python3
"""PF: prefill profile / gate driver through ServeEngine (deployment opts: DFlash taps, MTP prefill, PLD index, QS, 4 slots, disk PLE table, compute_chunk 4096).
modes (--mode): speed   TTFT / prefill_ms / tok/s per prompt length, cold, median of --reps (use_cache off)
                nsys    the same with cuProfilerStart / Stop around each request (nsys --capture-range=cudaProfilerApi --capture-range-end=repeat)
                digest  per length: state digest + DFlash ring hash + first --n generated tokens (greedy, DFlash), written to --json; compare two runs with `cmp`
                cached  cold 30K + cached follow-up (snapshot restore + tail prefill): TTFT and digests
usage: pf_prof.py --model /model --mode speed --lens 4096,32768 --max-seq 270000 --json OUT"""
import argparse
import ctypes
import hashlib
import json
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_dflash"))
STOP = [248046, 248044]
try:
    _cu = ctypes.CDLL("libcuda.so.1")
except OSError:
    _cu = None


def exact_ids(n):
    """exact-length prefix of the frozen real-text prompt (chunk-boundary lengths)"""
    src = json.load(open(os.path.join(ROOT, "goldens", "long", "l128k", "tokens.json")))["input_ids"]
    return [int(x) for x in src[:n]]


def prompt_ids(model, n):
    if os.environ.get("PF_EXACT") == "1":
        return exact_ids(n)
    from qs_bench import long_prompt
    ids = long_prompt(model, n)
    return ids[:n] if len(ids) >= n else ids


def run(eng, ids, n, **kw):
    s = eng.start(np.asarray(ids, np.int32), n, STOP, spec=True, spec_k=-1, **kw)
    toks = []
    while True:
        out, st = s.poll(200)
        toks += [int(x) for x in out]
        if st == 2:
            break
    if s.finish_reason == "error":
        raise RuntimeError(s.error)
    return toks, s.stats()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--mode", default="speed")
    ap.add_argument("--lens", default="4096,32768")
    ap.add_argument("--max-seq", type=int, default=270000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--json", default="")
    ap.add_argument("--ngram", default="/ngram/ple_q4m.sidecar")
    a = ap.parse_args()
    import _dgxi_q4m as q
    opts = dict(q.RECOMMENDED_OPTS, max_seq=a.max_seq, arena_mib=1024, kv_fmt=0, slots=a.slots)
    if a.ngram and os.path.exists(a.ngram):
        opts.update(ngram_mode=2, ngram_sidecar=a.ngram, ngram_threads=128, ngram_lru_mib=128, ngram_early=True, ngram_direct=False)
    dvo = os.path.join(ROOT, "server", "draft_order_q4m.bin")
    if os.path.isfile(dvo):
        opts.update(draft_order=dvo, draft_vocab=32768)
    if os.environ.get("PF_OPTS"):
        opts.update(json.loads(os.environ["PF_OPTS"]))
    print("opts", opts, flush=True)
    eng = q.ServeEngine.load(a.model, opts)
    eng.set_cache_budget(float(os.environ.get("PF_CACHE_GIB", "4")))
    lens = [int(x) for x in a.lens.split(",")]
    res = dict(opts={k: str(v) for k, v in opts.items()}, rows=[])
    warm = np.asarray([1000 + (i * 7919) % 200000 for i in range(4300)], np.int32)
    for _ in range(2):  # warm-ups: workspace growth to the compute chunk, kernels
        run(eng, warm, 2, use_cache=False)
    if a.mode == "cached":
        ids = prompt_ids(a.model, lens[0])
        for rep in range(a.reps):
            eng.cache_clear()
            tag = [(1000 + rep * 17 + i) % 200000 for i in range(8)]  # unique prefix: cold
            p1 = tag + ids[8:]
            t1, s1 = run(eng, p1, a.n, digest=True, snap_at=[len(p1) // 2 // 1024 * 1024, len(p1) - 1500])
            p2 = p1 + [int(x) for x in t1[:-1]] + ids[100:160]  # the follow-up: same prefix + new tail
            t2, s2 = run(eng, p2, a.n, digest=True)
            res["rows"].append(dict(rep=rep, P1=len(p1), P2=len(p2), cold=dict(ttft=s1["ttft_ms"], prefill=s1["prefill_ms"], digest=s1.get("digest"), ring=s1.get("df_ring_hash"), toks=hashlib.sha1(np.array(t1).tobytes()).hexdigest()[:12]),
                                    follow=dict(ttft=s2["ttft_ms"], prefill=s2["prefill_ms"], cached=s2["cached_tokens"], restore_ms=s2["restore_ms"], digest=s2.get("digest"), ring=s2.get("df_ring_hash"), toks=hashlib.sha1(np.array(t2).tobytes()).hexdigest()[:12])))
            print(json.dumps(res["rows"][-1]), flush=True)
    else:
        for n in lens:
            ids = prompt_ids(a.model, n)
            ts, ps = [], []
            for rep in range(2 if a.mode == "nsys" else (a.reps if a.mode != "digest" else 1)):
                eng.cache_clear()
                cap = a.mode == "nsys" and rep == 1 and _cu
                if cap:
                    _cu.cuProfilerStart()
                toks, st = run(eng, ids, 2 if a.mode != "digest" else a.n, digest=True, use_cache=False)
                if cap:
                    _cu.cuProfilerStop()
                ts.append(st["ttft_ms"])
                ps.append(st["prefill_ms"])
                row = dict(n=len(ids), ttft_ms=st["ttft_ms"], prefill_ms=st["prefill_ms"], tok_s=len(ids) / st["prefill_ms"] * 1000, digest=st.get("digest"),
                           ring=st.get("df_ring_hash"), toks=hashlib.sha1(np.array(toks).tobytes()).hexdigest()[:16], drafter=st.get("drafter"), ntoks=len(toks))
                print(json.dumps(row), flush=True)
            res["rows"].append(dict(row, ttft_all=ts, prefill_all=ps, tok_s_median=len(ids) / statistics.median(ps) * 1000))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    eng.shutdown()


if __name__ == "__main__":
    main()
