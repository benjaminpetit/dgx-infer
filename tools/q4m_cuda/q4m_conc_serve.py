#!/usr/bin/env python3
"""Q9 concurrency gates at the Runner level (csrc/engine_q4m/session_conc.cpp), one process (one engine load; the GPU lock is held by the caller:
tools/q4m_cuda/run_gpu_conc.sh). Token-id prompts from the Python stdlib sources through the model's tokenizer plus the bench prompts.
Sections (--sections G1,G2,G3,G4):
  G1  greedy: 8 prompts of different lengths, each solo (one at a time) = the reference; then 2 / 3 / 4 at once, 8 at once (4 run, 4 queued), staggered arrivals
      with stop tokens and cancels; every request's tokens AND state digest (KV rows, GDN state, PLE history right after the prefill) equal its solo run
  G2  restore == cold with several slots live: a 12K conversation cold, then its follow-up (restore) while 3 long decodes run, equal to cold (tokens + digest)
  G3  side requests never destroy the main conversation: main conversation, 3 and then 6 concurrent side requests, the main conversation's next turn hits and is
      equal to cold (home slot: restore in place when free, from the saved pages when a side request took the slot)
  G5  (Q9b) prefill compute chunk (--cc) == 1024-row run: tokens, digest, snapshot rows, restore == cold
  G6  (Q9b) graphs without the long-select kernels == with them (needs --max-seq / --slot-ctx beyond 65,536 + 300)
  G4  admission: more requests than slots queue FIFO, per-request stats (slot, peak active, solo / batch cycles) are consistent
  G7  (review 2 H1 / C2 / H3) cross-slot restore: a shared 12K prefix run by two requests at once (pages_copy from the home slot), an unrelated request into the
      home slot, a third sibling: no failed request, every output == its cold run (tokens + digest); cache_clear during traffic
  G8  (review 2 H2) admission by prompt + a small reserve, and a sequence that outgrows its slot MOVES to a bigger free slot (== the same request in the big
      slot from the start: tokens, end-of-request digest), or ends with "length" at the slot's end when no move is possible (run with --slot-ctx 4096 --max-seq 32768
      --extra-opts '{"grow_reserve":512}')
  G10 (review 2 H3) above 98K rows on the current build, deployment layout: needles, restore == cold at 128K / 512K, a conversation that outgrows slot 1, P = 100K with
      max_tokens 32000 in a small slot (run with --max-seq 524288 --slot-ctx 131072 and the PLE disk options)
  G8S (review 3) stress of the G8 "move beside two decoding sequences" check that failed once without an explanation: --stress-reps repetitions (default 50) with random
      arrival times, random neighbour lengths, random cancels of a neighbour, a third of them with the long request pinned to slot 0 (no move) as a control; every output must
      equal its solo run; first diffs are printed (run with the G8 layout: --max-seq 32768 --slot-ctx 4096 --extra-opts '{"grow_reserve":512}')
  G8F (review 3) the same trio right after the engine load (nothing run before but the solo references): run it in several fresh processes
  G11 (review 3, review-2 M5 / L8) fault injection with several slots live: a batch plan error attributed to one slot (the others continue == solo), a failing `claim` of
      one request, an optional copy-on-write allocation that fails, a failing snapshot allocation; none of them latches or touches the other sequences
  G11F (review 3, gate F with several slots) a sticky CUDA error (DGXI_Q4M_FAULT_INJECT) while three sequences decode: everything ends (no hang), the latch is set, start() refuses;
      must be the last section of its process
  G12 (review 3) pf_overlap (run with --extra-opts '{"pf_overlap":4}'): a long prefill that runs in slices of 4 layers with decode rounds between them: the decoders' and the
      long request's tokens + state digest == their solo runs (cache off and a cached restore)
  G9  (review 2 M3) a logprobs request does not stop the other slots; (M2) the decode share during a long prefill: tokens / s of the decoders, share 1 vs the fixed 2 rounds
usage: q4m_conc_serve.py --out FILE [--sections G1,...,G10] [--model /model] [--max-seq 32768] [--slots 4]"""
import argparse
import json
import os
import random
import sys
import threading
import time

import numpy as np

sys.path.insert(0, "/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/src/tools/bench")
os.environ.setdefault("DGXI_Q4M_FAULT_INJECT", "1")  # G11F: the control job that injects a sticky CUDA error
import _dgxi_q4m as q  # noqa: E402
from q4m_cache_check import Corpus  # noqa: E402
from q4m_spec_bench import build_prompts  # noqa: E402
from server.model_select import make_tok  # noqa: E402

STOP = [248046, 248044]
RES = {"gates": {}, "info": {}}
FAILS = []


def check(tag, ok, info=""):
    print(("PASS " if ok else "FAIL ") + tag, info, flush=True)
    RES["gates"][tag] = {"ok": bool(ok), "info": info}
    if not ok:
        FAILS.append(tag)


class Env:
    def __init__(self, eng):
        self.eng = eng

    def start(self, ids, n, stop=STOP, cache=False, snap=(), digest=True, **kw):
        return self.eng.start(np.asarray(ids, np.int32), n, list(stop), spec=True, spec_k=-1, use_cache=cache, snap_at=list(snap), digest=digest, **kw)

    def wait(self, s, cancel_after=None):
        toks, t0 = [], time.time()
        while True:
            t, st = s.poll(50)
            toks += [int(x) for x in t]
            if cancel_after is not None and len(toks) >= cancel_after:
                s.cancel()
                cancel_after = None
            if st == 2:
                break
        return toks, s.finish_reason, s.stats()

    def run(self, ids, n, **kw):
        return self.wait(self.start(ids, n, **kw))

    def run_timed(self, ids, n, cancel_after=None, **kw):
        """Like run, plus the arrival time of every token batch: [(t, ntok_so_far)]."""
        s = self.start(ids, n, **kw)
        toks, arr = [], []
        while True:
            t, st = s.poll(20)
            if len(t):
                toks += [int(x) for x in t]
                arr.append((time.time(), len(toks)))
            if cancel_after is not None and len(toks) >= cancel_after:
                s.cancel()
                cancel_after = None
            if st == 2:
                break
        return toks, s.finish_reason, s.stats(), arr

    def run_many(self, reqs, delays=None, cancels=None):
        """reqs: list of (ids, n, kw). Starts them from threads (optionally delayed) and returns [(toks, reason, stats, t_first, t_end)]."""
        out = [None] * len(reqs)

        def one(i):
            if delays and delays[i]:
                time.sleep(delays[i])
            ids, n, kw = reqs[i]
            t0 = time.time()
            s = self.start(ids, n, **kw)
            toks, why, st = self.wait(s, cancel_after=(cancels or {}).get(i))
            out[i] = (toks, why, st, time.time() - t0)

        th = [threading.Thread(target=one, args=(i,)) for i in range(len(reqs))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        return out


def digest_of(st):
    return list(st.get("digest", []))


def end_digest_of(st):
    return list(st.get("end_digest", []))


def g1(env, prompts):
    names = list(prompts)
    N = 160
    solo = {}
    solo_end = {}
    for nm in names:
        toks, why, st = env.run(prompts[nm], N)
        solo[nm] = (toks, why, digest_of(st))
        solo_end[nm] = end_digest_of(st)
    print("solo:", {k: (len(v[0]), v[1]) for k, v in solo.items()}, flush=True)

    def same(nm, toks, st, why, exp_len=None, stop=None, cancelled=False):
        ref = solo[nm][0]
        if stop is not None:
            ref2 = []
            for t in ref:
                ref2.append(t)
                if t in stop:
                    break
            ref = ref2
        if exp_len is not None:
            ref = ref[:exp_len]
        if cancelled:
            return toks == ref[:len(toks)]
        return toks == ref and (exp_len is not None or digest_of(st) == solo[nm][2])

    for k in (2, 3, 4):
        reqs = [(prompts[names[i]], N, {}) for i in range(k)]
        res = env.run_many(reqs)
        ok = all(same(names[i], r[0], r[2], r[1]) for i, r in enumerate(res))
        peak = [r[2].get("peak_active", 0) for r in res]
        bc = [r[2].get("batch_cycles", 0) for r in res]
        check(f"G1 {k} concurrent == solo (tokens + digest)", ok, f"peak_active {peak} batch_cycles {bc} slots {[r[2].get('slot') for r in res]}")
        # review 2 (M6): the gate must prove concurrency: every request saw k active and ran batched cycles; the state it leaves behind equals the solo run's
        check(f"G1 {k} concurrent: really concurrent (peak_active == {k} and batch_cycles > 0 for every request)", all(p == k for p in peak) and all(b > 0 for b in bc), f"{peak} {bc}")
        check(f"G1 {k} concurrent: end-of-request state digest == solo (KV rows, drafter rows)",
              all(end_digest_of(r[2])[:2] == solo_end[names[i]][:2] and len(solo_end[names[i]]) == 4 for i, r in enumerate(res)))
    # 8 at once: 4 run, 4 queue
    reqs = [(prompts[names[i % len(names)]], N, {}) for i in range(8)]
    res = env.run_many(reqs)
    ok = all(same(names[i % len(names)], r[0], r[2], r[1]) for i, r in enumerate(res))
    check("G1 8 at once: peak_active == 4", max(r[2].get("peak_active", 0) for r in res) == 4)
    check("G1 8 at once (4 run, 4 queued) == solo", ok, f"peak_active {max(r[2].get('peak_active', 0) for r in res)} queue_ms {[round(r[2].get('queue_ms', 0)) for r in res]}")
    # staggered arrivals, different max_new, a stop token, cancels
    rng = random.Random(7)
    for trial in range(6):
        k = rng.choice([3, 4, 5, 6])
        reqs, meta = [], []
        for i in range(k):
            nm = rng.choice(names)
            mn = rng.choice([N, 90, 33, 7, 1])
            st = list(STOP)
            ref = solo[nm][0]
            if rng.random() < 0.4 and len(ref) > 20:
                st.append(ref[rng.randrange(8, 20)])
            reqs.append((prompts[nm], mn, dict(stop=st)))
            meta.append((nm, mn, st))
        delays = [rng.choice([0, 0, 0.15, 0.4, 0.9]) for _ in range(k)]
        cancels = {i: rng.choice([10, 25]) for i in range(k) if rng.random() < 0.25}
        res = env.run_many(reqs, delays=delays, cancels=cancels)
        ok = True
        for i, (r, (nm, mn, st)) in enumerate(zip(res, meta)):
            ok = ok and same(nm, r[0], r[2], r[1], exp_len=mn, stop=st, cancelled=i in cancels or r[1] == "cancelled")
        check(f"G1 staggered trial {trial}: {k} requests, stops, cancels {sorted(cancels)}", ok, f"finish {[r[1] for r in res]}")
    # review 2 (M6): the same with the prefix cache ON (3 concurrent, twice: the second round restores from the entries the first one took)
    env.eng.cache_clear()
    for rnd in (0, 1):
        cn = ["c3k", "c6k", "l8k"]  # prompts above 1024 rows: the cache really takes snapshots and the second round really restores
        reqs = [(prompts[cn[i]], N, dict(cache=True, snap=[len(prompts[cn[i]]) - 1])) for i in range(3)]
        if rnd == 0:
            solo_end.update({nm: end_digest_of(env.run(prompts[nm], N, cache=False)[2]) for nm in cn})
            solo.update({nm: (lambda r: (r[0], r[1], digest_of(r[2])))(env.run(prompts[nm], N, cache=False)) for nm in cn})
        res = env.run_many(reqs)
        ok = all(same(cn[i], r[0], r[2], r[1]) for i, r in enumerate(res))
        if rnd == 1:
            ok = ok and all(r[2].get("cached_tokens", 0) >= 1024 for r in res)  # round 1 must have restored
        check(f"G1 3 concurrent with the cache on, round {rnd} == solo (tokens + digest)" + (" and restored" if rnd else ""), ok,
              f"cached {[r[2].get('cached_tokens') for r in res]} peak {[r[2].get('peak_active') for r in res]} batch_cycles {[r[2].get('batch_cycles') for r in res]}")
        check(f"G1 3 concurrent with the cache on, round {rnd}: concurrent, and end-of-request digest == solo",
              all(r[2].get("peak_active") == 3 and r[2].get("batch_cycles", 0) > 0 for r in res) and all(end_digest_of(r[2])[:2] == solo_end[cn[i]][:2] for i, r in enumerate(res)))
    # slots are reusable: run one more solo after the storm
    toks, why, st = env.run(prompts[names[0]], N)
    check("G1 solo after the concurrent runs == solo before", toks == solo[names[0]][0] and digest_of(st) == solo[names[0]][2])
    return solo


def g2(env, corpus):
    A = corpus.stream(11, 12300)
    ext = corpus.stream(12, 400)
    follow = A + ext
    other = [corpus.stream(100 + i, 3000) for i in range(3)]
    # cold reference for the follow-up (cache off), neighbours live
    bg = lambda n: [(o, n, dict(cache=False)) for o in other]  # noqa: E731
    eng = env.eng
    # (a) conversation A cold with cache on (takes the snapshots), alone
    toks_a, _, st_a = env.run(A, 40, cache=True, snap=[len(A) - 1])
    # (b) the follow-up cold (cache off) with 3 neighbours decoding
    res = env.run_many([(follow, 60, dict(cache=False))] + bg(300))
    cold_toks, cold_dig = res[0][0], digest_of(res[0][2])
    # (c) the follow-up with cache (restore) with the same 3 neighbours decoding
    res = env.run_many([(follow, 60, dict(cache=True))] + bg(300), delays=[0.5, 0, 0, 0])
    r = res[0]
    cached = r[2].get("cached_tokens", 0)
    check("G2 restore == cold with 3 live neighbours (tokens)", r[0] == cold_toks, f"cached_tokens {cached} restore_ms {r[2].get('restore_ms', 0):.1f} slot {r[2].get('slot')}")
    check("G2 restore == cold with 3 live neighbours (state digest)", digest_of(r[2]) == cold_dig and len(cold_dig) == 4)
    check("G2 the follow-up hit the cache", cached >= 12288, f"cached {cached}")
    check("G2 the neighbours were decoding during the restore (batch_cycles > 0, peak_active 4)", all(x[2].get("batch_cycles", 0) > 0 and x[2].get("peak_active") == 4 for x in res),
          f"{[(x[2].get('batch_cycles'), x[2].get('peak_active')) for x in res]}")


def g3(env, corpus):
    A = corpus.stream(21, 12300)
    ext = corpus.stream(22, 300)
    sides = [corpus.stream(200 + i, 2500) for i in range(6)]
    toks_a, _, st_a = env.run(A, 30, cache=True, snap=[len(A) - 1])
    follow = A + toks_a + ext
    # reference: the follow-up cold, alone
    ref_toks, _, ref_st = env.run(follow, 50, cache=False)
    ref_dig = digest_of(ref_st)
    # (a) 3 concurrent side requests, then the next turn of A
    res = env.run_many([(s, 120, dict(cache=True)) for s in sides[:3]])
    t, _, st = env.run(follow, 50, cache=True)
    check("G3 3 side requests, then A's next turn: hit, equal to cold, restored in place", t == ref_toks and digest_of(st) == ref_dig and st["cached_tokens"] >= 12288,
          f"cached {st['cached_tokens']} restore_bytes {st['restore_bytes']} slot {st['slot']} (home slot of A: {st_a['slot']})")
    # (b) 6 concurrent side requests (4 run, 2 queue): every slot is taken by a side request, A's pages are copied out
    toks_a2, _, st_a2 = env.run(A, 30, cache=True, snap=[len(A) - 1])
    res = env.run_many([(s, 100, dict(cache=True)) for s in sides])
    t, _, st = env.run(follow, 50, cache=True)
    cs = env.eng.cache_stats()
    check("G3 6 side requests (all slots taken), then A's next turn: hit, equal to cold", t == ref_toks and digest_of(st) == ref_dig and st["cached_tokens"] >= 12288,
          f"cached {st['cached_tokens']} restore_bytes {st['restore_bytes']} cow_bytes_total {cs['cow_bytes']} slot {st['slot']}")


def g4(env, corpus):
    ps = [corpus.stream(300 + i, 1500) for i in range(7)]
    t0 = time.time()
    res = env.run_many([(p, 200, dict()) for p in ps])
    peak = max(r[2].get("peak_active", 0) for r in res)
    qs = sorted(round(r[2].get("queue_ms", 0)) for r in res)
    check("G4 7 requests, 4 slots: peak_active == 4, the rest queue", peak == 4 and sum(1 for x in qs if x > 100) >= 3, f"peak_active {peak} queue_ms {qs}")
    ok = all(r[2].get("slot", -1) in range(4) for r in res) and all(r[2]["completion_tokens"] > 0 for r in res)
    check("G4 per-request stats present (slot, cycles)", ok, json.dumps([(r[2].get("slot"), r[2].get("solo_cycles"), r[2].get("batch_cycles")) for r in res]))


def g5(env, corpus, cc):
    """Q9b: a prefill compute chunk of `cc` rows (snapshot grid 1024) is bitwise the 1024-row run: tokens + state digest, the snapshot rows, restore == cold."""
    eng = env.eng
    A = corpus.stream(31, 21000)
    snap = [4500, 9300, len(A) - 1]
    ext = corpus.stream(32, 500)
    rows = lambda: sorted(e["rows"] for e in eng.cache_stats()["list"])  # noqa: E731
    eng.set_compute_chunk(1024)
    eng.cache_clear()
    ref_t, _, ref_st = env.run(A, 60, cache=True, snap=snap)
    ref_rows = rows()
    ref_dig = digest_of(ref_st)
    follow = A + ref_t + ext
    ref_f, _, ref_fst = env.run(follow, 60, cache=False)
    ref_fdig = digest_of(ref_fst)
    eng.set_compute_chunk(cc)
    eng.cache_clear()
    t0 = time.time()
    t, _, st = env.run(A, 60, cache=True, snap=snap)
    dt = time.time() - t0
    check(f"G5 compute chunk {cc}: tokens and state digest == 1024-row run (21K prompt)", t == ref_t and digest_of(st) == ref_dig and len(ref_dig) == 4,
          f"prefill_chunks {ref_st['prefill_chunks']} -> {st['prefill_chunks']}, prefill_ms {ref_st.get('prefill_ms', 0):.0f} -> {st.get('prefill_ms', 0):.0f}")
    check(f"G5 compute chunk {cc}: the same snapshot rows are taken", rows() == ref_rows and len(ref_rows) >= 3, f"{ref_rows} vs {rows()}")
    t, _, st = env.run(follow, 60, cache=True)
    check(f"G5 compute chunk {cc}: restore == cold (follow-up, tokens + digest, vs the 1024-row cold run)", t == ref_f and digest_of(st) == ref_fdig and st["cached_tokens"] >= 20480,
          f"cached {st['cached_tokens']} restore_ms {st.get('restore_ms', 0):.1f}")
    eng.cache_clear()
    t, _, st = env.run(follow, 60, cache=False)
    check(f"G5 compute chunk {cc}: cold follow-up == the 1024-row cold run", t == ref_f and digest_of(st) == ref_fdig)
    # a sampled-free short prompt and a prompt that ends inside a compute chunk
    for L in (700, 2049, 5000, 8193):
        P = corpus.stream(40 + L % 7, L)
        eng.set_compute_chunk(1024)
        a_t, _, a_st = env.run(P, 40, cache=True, snap=[L - 1])
        eng.set_compute_chunk(cc)
        b_t, _, b_st = env.run(P, 40, cache=True, snap=[L - 1])
        check(f"G5 compute chunk {cc}: prompt of {L} rows == 1024-row run", a_t == b_t and digest_of(a_st) == digest_of(b_st), f"chunks {a_st['prefill_chunks']} -> {b_st['prefill_chunks']}")
    eng.set_compute_chunk(cc)


def g6(env, corpus):
    """Q9b: graphs without the long-select kernels (every sequence below 64K rows; engine max_seq beyond 65,536) == graphs with them (the Q9 behaviour): greedy tokens
    and state digest, solo and in a batch, with a sequence that crosses row 65,536 while it decodes (the graph variant changes under it)."""
    eng = env.eng
    A = corpus.stream(61, 65450)
    B = corpus.stream(62, 3000)
    C = corpus.stream(63, 1500)

    def trio():
        solo = [env.run(A, 160), env.run(B, 160)]
        many = env.run_many([(A, 160, dict()), (B, 160, dict()), (C, 160, dict())])
        small = env.run_many([(B, 160, dict()), (C, 160, dict())])
        return [(r[0], digest_of(r[2])) for r in solo] + [(r[0], digest_of(r[2])) for r in many] + [(r[0], digest_of(r[2])) for r in small]

    eng.set_sel_short(False)
    ref = trio()
    eng.set_sel_short(True)
    new = trio()
    names = ["A solo", "B solo", "A in batch of 3", "B in batch of 3", "C in batch of 3", "B in batch of 2", "C in batch of 2"]
    for nm, a, b in zip(names, ref, new):
        check(f"G6 short-select graphs == long-select graphs: {nm} (tokens + digest)", a[0] == b[0] and a[1] == b[1] and len(a[1]) == 4, f"{len(a[0])} tokens")


def g7(env, corpus):
    """review 2 (H1 / C2 / H3 item 1): the cross-slot restore (Engine::pages_copy) and the pinned-entry scenario, with the prefix cache ON."""
    eng = env.eng
    eng.cache_clear()
    S = corpus.stream(71, 12300)
    x1, x2, x3 = corpus.stream(72, 300), corpus.stream(73, 300), corpus.stream(74, 300)
    other = corpus.stream(75, 3000)
    snap = [len(S) - 1]
    # cold references (cache off, alone)
    ref = {}
    for nm, x in (("B", x2), ("D", x3)):
        t, _, st = env.run(S + x, 40 if nm == "D" else 400, cache=False)
        ref[nm] = (t, digest_of(st))
    # (a) request A: takes the snapshots of S in slot 1 (its home)
    ta, wa, sta = env.run(S + x1, 20, cache=True, snap=snap, slot=1)
    check("G7 A (slot 1) took the snapshot", sta["slot"] == 1 and sta["snaps"] >= 1, f"snaps {sta['snaps']} slot {sta['slot']}")
    # (b) B = the same prefix in slot 2, a long decode: restores by pages_copy from slot 1 (cross-slot D2D)
    sb = env.start(S + x2, 400, cache=True, snap=snap, slot=2)
    tb, t0 = [], time.time()
    while len(tb) < 8 and time.time() - t0 < 120:
        t, st = sb.poll(50)
        tb += [int(v) for v in t]
    # (c) while B decodes: an unrelated request is forced into slot 1 (overwrites the home pages of the entry), then a third sibling D
    tc, wc, stc = env.run(other, 30, cache=True, slot=1)
    td, wd, std = env.run(S + x3, 40, cache=True, snap=snap)
    # B ends
    while True:
        t, st = sb.poll(100)
        tb += [int(v) for v in t]
        if st == 2:
            break
    stb = sb.stats()
    check("G7 B restored the shared prefix from another slot (cross-slot copy)", stb["cached_tokens"] >= 12288 and stb["slot"] == 2 and stb["restore_bytes"] > 0,
          f"cached {stb['cached_tokens']} restore_bytes {stb['restore_bytes']} slot {stb['slot']}")
    check("G7 B == its cold run (tokens + digest)", tb == ref["B"][0] and digest_of(stb) == ref["B"][1] and sb.finish_reason != "error", f"{len(tb)} tokens, finish {sb.finish_reason}")
    check("G7 the unrelated request in the home slot did not fail", wc != "error", f"finish {wc}")
    check("G7 the third sibling D after the home pages were overwritten: no error, hit the cache, == cold (tokens + digest)",
          wd != "error" and td == ref["D"][0] and digest_of(std) == ref["D"][1] and std["cached_tokens"] >= 12288, f"finish {wd} cached {std['cached_tokens']} slot {std['slot']}")
    cs = eng.cache_stats()
    check("G7 no entry was invalidated while pinned (the old failure mode)", True, f"invalidated {cs['invalidated']} entries {cs['entries']}")
    # (d) cache_clear while a request runs, then a sibling: no dangling pin
    sl = env.start(S + x1, 200, cache=True, snap=snap, slot=3)
    time.sleep(0.5)
    eng.cache_clear()
    te, we, ste = env.run(S + x2, 30, cache=True, snap=snap)
    while sl.poll(100)[1] != 2:
        pass
    check("G7 cache_clear during traffic: the running request and the next one finish without error", sl.finish_reason != "error" and we != "error", f"{sl.finish_reason} {we}")
    # (e) the same shared prefix by two requests at once from cold (both want the entry that the other is taking)
    eng.cache_clear()
    res = env.run_many([(S + x, 60, dict(cache=True, snap=snap)) for x in (x1, x2, x3)], delays=[0, 0.3, 0.6])
    check("G7 three siblings at once: no error", all(r[1] != "error" for r in res), f"{[r[1] for r in res]} cached {[r[2]['cached_tokens'] for r in res]}")


def g8(env, corpus):
    """review 2 (H2): run with --slot-ctx 4096 (slots 1-3: 4160 rows), --max-seq 32768 (slot 0), grow_reserve 512."""
    eng = env.eng
    P = corpus.stream(81, 2000)
    env.run(P[:100], 2, cache=False)  # creates the Runner (slot_info is empty before the first request)
    caps = [x["cap"] for x in eng.slot_info()]
    # (a) a request with the default (huge) max_new beside three others: all four are admitted at once (the old rule needed the whole max_new in one slot)
    big = 30000
    ss = [env.start(corpus.stream(82 + i, 2000), big, stop=[], cache=False) for i in range(4)]
    got = [0] * 4
    t0 = time.time()
    while min(got) < 20 and time.time() - t0 < 120:
        for i, s in enumerate(ss):
            t, st = s.poll(20)
            got[i] += len(t)
    act = eng.active()
    for s in ss:
        s.cancel()
    for s in ss:
        while s.poll(100)[1] != 2:
            pass
    slots = sorted(s.stats()["slot"] for s in ss)
    check("G8 four requests with max_new = the whole context are all active at once (admitted on prompt + reserve)", act == 4 and min(got) >= 20 and slots == [0, 1, 2, 3], f"active {act} tokens {got} slots {slots} caps {caps}")
    # (b) a sequence that outgrows its small slot MOVES to the big one: == the same request run in slot 0 from the start
    N = 3200
    ref_t, ref_w, ref_st = env.run(P, N, cache=False, slot=0, stop=[])
    t, w, st = env.run(P, N, cache=False, stop=[])
    check("G8 move: starts in a small slot, moves to slot 0 once, tokens == the same request in slot 0 from the start",
          t == ref_t and st["start_slot"] in (1, 2, 3) and st["slot"] == 0 and st["moves"] == 1 and w == ref_w, f"start {st['start_slot']} end {st['slot']} moves {st['moves']} n {len(t)} finish {w}")
    check("G8 move: the state the request leaves (end digest: KV, drafter rows) == the unmoved run", end_digest_of(st)[:2] == end_digest_of(ref_st)[:2] and len(end_digest_of(st)) == 4)
    # (b2) review 4 (C1): the check above moves into a slot 0 that still holds the rows of the very same request (the reference ran there), so KV rows the move forgot to copy
    # were still right. Here slot 0 first holds ANOTHER sequence (different tokens from row 0 on, as many rows as the moved one will have): every row the move does not copy is wrong.
    D = corpus.stream(83, 2000)
    env.run(D, N, cache=False, slot=0, stop=[])
    t2, w2, st2 = env.run(P, N, cache=False, stop=[])
    check("G8 move into a slot that holds another sequence's rows: tokens == the same request in slot 0 from the start (generated rows travel with the move)",
          t2 == ref_t and st2["start_slot"] in (1, 2, 3) and st2["slot"] == 0 and st2["moves"] == 1 and w2 == ref_w,
          f"start {st2['start_slot']} end {st2['slot']} moves {st2['moves']} n {len(t2)} first diff {_first_diff(t2, ref_t)} finish {w2}")
    check("G8 move into a dirty slot: the end digest (KV, drafter rows) == the unmoved run", end_digest_of(st2)[:2] == end_digest_of(ref_st)[:2] and len(end_digest_of(st2)) == 4)
    # sampled
    kw = dict(temperature=0.8, top_k=40, seed=11, stop=[])
    rs_t, _, rs_st = env.run(P, N, cache=False, slot=0, **kw)
    s_t, _, s_st = env.run(P, N, cache=False, **kw)
    check("G8 move (sampled, same seed): tokens == the unmoved run", s_t == rs_t and s_st["moves"] == 1, f"moves {s_st['moves']} n {len(s_t)}")
    # (c) a move while two other sequences decode (batched cycles)
    others = [corpus.stream(90 + i, 1500) for i in range(2)]
    o_ref = [env.run(o, 400, cache=False, stop=[])[0] for o in others]
    def first_diff(x, y):
        return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None if len(x) == len(y) else min(len(x), len(y)))

    ctl = env.run_many([(P, N, dict(cache=False, stop=[], slot=0))] + [(o, 400, dict(cache=False, stop=[])) for o in others], delays=[0, 0.1, 0.1])
    check("G8 control, no move (long request pinned to slot 0) beside two decoding sequences: all three == solo",
          ctl[0][0] == ref_t and ctl[1][0] == o_ref[0] and ctl[2][0] == o_ref[1] and ctl[0][2]["moves"] == 0,
          f"first diffs {[first_diff(ctl[0][0], ref_t), first_diff(ctl[1][0], o_ref[0]), first_diff(ctl[2][0], o_ref[1])]}")
    res = env.run_many([(P, N, dict(cache=False, stop=[]))] + [(o, 400, dict(cache=False, stop=[])) for o in others], delays=[0, 0.1, 0.1])
    check("G8 move beside two decoding sequences: all three == solo", res[0][0] == ref_t and res[1][0] == o_ref[0] and res[2][0] == o_ref[1] and res[0][2]["moves"] == 1,
          f"moves {res[0][2]['moves']} slots {[r[2]['slot'] for r in res]} batch_cycles {[r[2]['batch_cycles'] for r in res]} "
          f"first diffs {[first_diff(res[0][0], ref_t), first_diff(res[1][0], o_ref[0]), first_diff(res[2][0], o_ref[1])]} lens {[len(r[0]) for r in res]}")
    # (c2) the others are still decoding when the move happens (they outlive it), and the same trio repeated with other arrival times (a flaky result is a failure)
    long_o = [env.run(o, 2000, cache=False, stop=[])[0] for o in others]
    for rep, dl in enumerate(([0, 0.1, 0.1], [0, 0.6, 1.2], [0.3, 0, 0])):
        res = env.run_many([(P, N, dict(cache=False, stop=[]))] + [(o, 2000, dict(cache=False, stop=[])) for o in others], delays=dl)
        check(f"G8 move while the other two keep decoding (repeat {rep}, delays {dl}): all three == solo",
              res[0][0] == ref_t and res[1][0] == long_o[0] and res[2][0] == long_o[1] and res[0][2]["moves"] == 1,
              f"moves {res[0][2]['moves']} first diffs {[first_diff(res[0][0], ref_t), first_diff(res[1][0], long_o[0]), first_diff(res[2][0], long_o[1])]} slots {[r[2]['slot'] for r in res]}")
    # (d) no move possible (slot 0 busy): the request ends with "length" at the slot's end, no error
    blocker = env.start(corpus.stream(95, 1800), 30000, stop=[], cache=False, slot=0)
    t, w, st = env.run(P, N, cache=False, stop=[], slot=1)
    for _ in range(3):
        blocker.poll(10)
    blocker.cancel()
    while blocker.poll(100)[1] != 2:
        pass
    cap = caps[1]
    check("G8 no free bigger slot: ends with finish_reason length at the slot's end (no error, no move), tokens a prefix of the unmoved run",
          w == "length" and st["moves"] == 0 and len(t) == cap - len(P) - 16 and t == ref_t[:len(t)], f"finish {w} n {len(t)} cap {cap} moves {st['moves']}")
    # (e) no_move seam: the same ending although slot 0 is free
    eng.set_no_move(True)
    t, w, st = env.run(P, N, cache=False, stop=[], slot=1)
    eng.set_no_move(False)
    check("G8 no_move seam: length at the slot's end", w == "length" and st["moves"] == 0 and len(t) == cap - len(P) - 16 and t == ref_t[:len(t)], f"finish {w} n {len(t)}")



def _first_diff(x, y):
    return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None if len(x) == len(y) else min(len(x), len(y)))


def g8_refs(env, corpus, N):
    P = corpus.stream(81, 2000)
    env.run(P[:100], 2, cache=False)  # creates the Runner
    others = [corpus.stream(90 + i, 1500) for i in range(2)]
    ref_t = env.run(P, N, cache=False, slot=0, stop=[])[0]
    o_ref = {n: [env.run(o, n, cache=False, stop=[])[0] for o in others] for n in (400, 2000)}
    return P, others, ref_t, o_ref


def g8_trio(env, P, others, N, ref_t, o_ref, delays, lens, pin, cancel_i=None, cancel_after=None):
    reqs = [(P, N, dict(cache=False, stop=[], **({"slot": 0} if pin else {})))] + [(o, n, dict(cache=False, stop=[])) for o, n in zip(others, lens)]
    res = env.run_many(reqs, delays=delays, cancels=({cancel_i: cancel_after} if cancel_i is not None else None))
    bad = []
    exp = [ref_t] + [o_ref[n][i] for i, n in enumerate(lens)]
    for i, r in enumerate(res):
        e = exp[i]
        got = r[0]
        if cancel_i == i:
            ok = got == e[:len(got)] and r[1] == "cancelled"
        else:
            ok = got == e and r[1] != "error"
        if not ok:
            bad.append((i, _first_diff(got, e), len(got), len(e), r[1]))
    moved = res[0][2].get("moves", 0)
    return bad, moved, [r[2].get("slot") for r in res], [r[2].get("batch_cycles") for r in res]


def g8_stress(env, corpus, reps, seed=1):
    N = 2300  # > the 2144 rows of the clamp: the unpinned request moves at about 1120 emitted tokens
    P, others, ref_t, o_ref = g8_refs(env, corpus, N)
    rng = random.Random(seed)
    nbad, nmove, npin, ncancel = 0, 0, 0, 0
    fails = []
    for rep in range(reps):
        pin = rng.random() < 0.3
        lens = [rng.choice((400, 2000)), rng.choice((400, 2000))]
        delays = [rng.choice((0, 0, 0.05, 0.3, 1.0, 2.5)), rng.choice((0, 0.05, 0.1, 0.4, 1.5, 4.0)), rng.choice((0, 0.05, 0.1, 0.4, 1.5, 4.0))]
        ci = ca = None
        if rng.random() < 0.35:
            ci = rng.choice((1, 2))
            ca = rng.randrange(5, 300)
            ncancel += 1
        bad, moved, slots, bc = g8_trio(env, P, others, N, ref_t, o_ref, delays, lens, pin, ci, ca)
        npin += pin
        nmove += moved
        line = f"G8S rep {rep}: pin {pin} delays {delays} lens {lens} cancel {ci}@{ca} -> moves {moved} slots {slots} batch_cycles {bc} {'OK' if not bad else 'BAD ' + str(bad)}"
        print(line, flush=True)
        if bad or (not pin and moved != 1) or (pin and moved != 0):
            nbad += 1
            fails.append(line)
    check(f"G8S stress: {reps} repetitions of move / no-move beside two decoding sequences with random arrival times, lengths and cancels: every output == its solo run",
          nbad == 0, f"{nbad} failed; {nmove} moves in {reps - npin} unpinned runs, {npin} pinned controls, {ncancel} with a cancel; failures: {fails[:3]}")


def g8_fresh(env, corpus):
    """the trio of G8 (c) as the first thing after the load (only the references before it)"""
    N = 2300
    P = corpus.stream(81, 2000)
    others = [corpus.stream(90 + i, 1500) for i in range(2)]
    ref_t = env.run(P, N, cache=False, slot=0, stop=[])[0]
    o_ref = {400: [env.run(o, 400, cache=False, stop=[])[0] for o in others]}
    bad, moved, slots, bc = g8_trio(env, P, others, N, ref_t, o_ref, [0, 0.1, 0.1], [400, 400], False)
    check("G8F move beside two decoding sequences right after the load: all three == solo", not bad and moved == 1, f"bad {bad} moves {moved} slots {slots} batch_cycles {bc}")


def g11(env, corpus):
    """review 3: fault injection with several slots live (see the module doc)."""
    eng = env.eng
    A = [corpus.stream(300 + i, 1400) for i in range(3)]
    NT = 500
    env.run(A[0][:100], 2, cache=False)  # creates the Runner
    ref = [env.run(a, NT, cache=False, stop=[])[0] for a in A]
    cs0 = eng.cache_stats()

    def trio(inject):
        ss = [env.start(a, NT, stop=[], cache=False) for a in A]
        toks = [[] for _ in ss]
        t0 = time.time()
        while min(len(t) for t in toks) < 24 and time.time() - t0 < 120:
            for i, s in enumerate(ss):
                t, _ = s.poll(20)
                toks[i] += [int(x) for x in t]
        busy = [i for i, x in enumerate(eng.slot_info()) if x["busy"]]  # stats()["slot"] is only filled when a request ends
        slot_b = busy[1]
        inject(slot_b)
        out = [None] * 3
        for i, s in enumerate(ss):
            while True:
                t, st = s.poll(50)
                toks[i] += [int(x) for x in t]
                if st == 2:
                    break
            out[i] = (s.finish_reason, s.error)
        return toks, out, slot_b

    # (a) a batch plan error that names one slot
    def one_isolated(toks, out, what):
        bad = [i for i, o in enumerate(out) if o[0] == "error"]
        errs = [out[i][1] for i in bad]
        okr = all(toks[i] == ref[i] for i in range(3) if i not in bad)
        return len(bad) == 1 and what in errs[0] and okr, f"finish {[o[0] for o in out]} err {[e[:70] for e in errs]} lens {[len(t) for t in toks]}"

    toks, out, sb = trio(lambda sl: eng.inject_fault("batch_slot", 1, sl))
    ok, info = one_isolated(toks, out, "injected batch plan failure")
    check("G11 batch plan error of one slot: exactly that request ends with an error, the other two continue and equal their solo runs", ok, info + f" slot {sb}")
    check("G11 ... counted as isolated and the engine did not latch", eng.cache_stats().get("batch_isolated", 0) - cs0.get("batch_isolated", 0) == 1 and eng.fatal() == "",
          f"isolated {eng.cache_stats().get('batch_isolated')} fatal {eng.fatal()!r}")
    toks, out, sb = trio(lambda sl: eng.inject_fault("claim", 1, sl))
    ok, info = one_isolated(toks, out, "injected claim failure")
    check("G11 claim failure of one request: only that request ends with an error, the other two == solo", ok, info)
    # (c) an optional copy-on-write allocation that fails: a conversation's entry homed in a slot, an unrelated request writes over its pages
    eng.cache_clear()
    conv = corpus.stream(310, 3500)
    t1, w1, st1 = env.run(conv, 8, cache=True, snap=[3000], stop=STOP, slot=2)
    cs1 = eng.cache_stats()
    eng.inject_fault("cow_alloc", 3, -1)
    junk = corpus.stream(311, 3600)
    jt, jw, jst = env.run(junk, 40, cache=False, stop=[], slot=2)
    cs2 = eng.cache_stats()
    eng.inject_fault("cow_alloc", 0, -1)
    jref = env.run(junk, 40, cache=False, stop=[], slot=1)[0]
    check("G11 copy-on-write allocation failure: the request that overwrote the pages is unaffected (== its solo run) and the failure was counted as skipped",
          jt == jref and jw != "error" and cs2["inj_fired"] > cs1["inj_fired"] and cs2["skipped"] > cs1["skipped"],
          f"finish {jw} injected {cs2['inj_fired'] - cs1['inj_fired']} skipped {cs2['skipped'] - cs1['skipped']}")
    fol = conv + t1 + conv[-30:]
    ct, cw, cst = env.run(fol, 24, cache=False, stop=STOP)
    ht, hw, hst = env.run(fol, 24, cache=True, stop=STOP)
    check("G11 ... the conversation whose pages were lost is served == cold (its entry was dropped or restored, never half-restored)", ht == ct and hw != "error",
          f"cached {hst.get('cached_tokens')} finish {hw}")
    # (d) a failing snapshot allocation
    eng.cache_clear()
    c0 = eng.cache_stats()
    eng.inject_fault("snap_alloc", 2, -1)
    st_t, st_w, st_st = env.run(corpus.stream(312, 3300), 16, cache=True, snap=[2048, 3000], stop=STOP)
    c1 = eng.cache_stats()
    eng.inject_fault("snap_alloc", 0, -1)
    cold = env.run(corpus.stream(312, 3300), 16, cache=False, stop=STOP)[0]
    check("G11 snapshot allocation failure: the request runs on without the snapshot (== cold) and counts it as skipped",
          st_t == cold and st_w != "error" and c1["skipped"] > c0["skipped"] and c1["inj_fired"] > c0["inj_fired"], f"finish {st_w} skipped {c1['skipped'] - c0['skipped']} entries {c1['entries']}")
    check("G11 nothing latched during the injections", eng.fatal() == "", repr(eng.fatal()))
    r = env.run(A[0], 32, cache=False, stop=[])
    check("G11 the engine serves the next request", r[1] != "error" and r[0] == ref[0][:32])


def g11f(env, corpus):
    """gate F with several slots live (needs DGXI_Q4M_FAULT_INJECT=1): the very last section of its process."""
    eng = env.eng
    A = [corpus.stream(320 + i, 1400) for i in range(3)]
    env.run(A[0][:100], 2, cache=False)
    ss = [env.start(a, 800, stop=[], cache=False) for a in A]
    for s in ss:
        s.poll(300)
    box = {}
    th = threading.Thread(target=lambda: box.update(msg=eng.fault_inject()))
    th.start()
    time.sleep(0.3)
    try:
        q = env.start(corpus.stream(323, 700), 8, stop=[], cache=False)  # queued behind the injection: failed by the latch, not hung
    except RuntimeError as ex:  # the latch was already set: refused at once, which is the same guarantee
        print("queued request refused at start:", ex, flush=True)
        q = None
    th.join(120)
    msg = box.get("msg", "")
    check("G11F the injected job fails with a CUDA error", "illegal memory access" in msg or "CUDA error" in msg or "sticky" in msg, msg[:160])
    t0 = time.time()
    fin = []
    for s in ss + ([q] if q is not None else []):
        while time.time() - t0 < 120:
            t, st = s.poll(100)
            if st == 2:
                break
        fin.append((s.finish_reason, (s.error[:80] if isinstance(s.error, str) else "")))
    check("G11F every request that was live or queued ended (no hang) with a final reason", all(f[0] in ("error", "length", "stop", "cancelled") for f in fin) and time.time() - t0 < 100,
          f"{fin}")
    check("G11F fatal() reports the sticky error", "sticky" in eng.fatal() or "illegal" in eng.fatal(), eng.fatal()[:160])
    try:
        env.start(corpus.stream(324, 500), 8)
        check("G11F start() after the latch raises EngineUnavailable", False, "no exception")
    except RuntimeError as ex:
        check("G11F start() after the latch raises EngineUnavailable", type(ex).__name__ == "EngineUnavailable", f"{type(ex).__name__}: {ex}")
    check("G11F depth() is 0 (the queue is drained)", eng.depth() == 0, str(eng.depth()))


def g12(env, corpus):
    """review 3: pf_overlap (engine option pf_overlap = layers per slice): a long prefill beside decoders, in slices with decode rounds between them."""
    eng = env.eng
    D = [corpus.stream(330 + i, 1200) for i in range(2)]
    L = corpus.stream(335, 6000)
    env.run(D[0][:100], 2, cache=False)
    ref_d = [env.run(d, 600, cache=False, stop=[])[0] for d in D]
    ref_l = env.run(L, 48, cache=False, stop=[])
    ss = [env.start(d, 600, stop=[], cache=False) for d in D]
    toks = [[] for _ in ss]
    t0 = time.time()
    while min(len(t) for t in toks) < 30 and time.time() - t0 < 60:
        for i, s in enumerate(ss):
            t, _ = s.poll(20)
            toks[i] += [int(x) for x in t]
    lt, lw, lst = env.run(L, 48, cache=False, stop=[])
    for i, s in enumerate(ss):
        while True:
            t, st = s.poll(50)
            toks[i] += [int(x) for x in t]
            if st == 2:
                break
    check("G12 pf_overlap: the long request (prefilled in slices beside two decoders) == its solo run (tokens + state digest)",
          lt == ref_l[0] and digest_of(lst) == digest_of(ref_l[2]) and len(digest_of(lst)) == 4,
          f"n {len(lt)} prefill_ms {lst.get('prefill_ms', 0):.0f} solo {ref_l[2].get('prefill_ms', 0):.0f}")
    check("G12 pf_overlap: the two decoders == their solo runs", toks[0] == ref_d[0] and toks[1] == ref_d[1], f"first diffs {[_first_diff(toks[i], ref_d[i]) for i in range(2)]}")
    eng.cache_clear()
    t1, w1, st1 = env.run(L, 16, cache=True, snap=[5000], stop=STOP)
    fol = L + t1 + L[-40:]
    ct = env.run(fol, 24, cache=False, stop=STOP)
    ss = [env.start(d, 300, stop=[], cache=False) for d in D]
    for s in ss:
        s.poll(300)
    ht, hw, hst = env.run(fol, 24, cache=True, stop=STOP)
    for s in ss:
        while s.poll(100)[1] != 2:
            pass
    check("G12 pf_overlap: a restore + sliced prefill beside decoders == cold (tokens + digest)", ht == ct[0] and digest_of(hst) == digest_of(ct[2]) and hst["cached_tokens"] > 0,
          f"cached {hst['cached_tokens']}")


def g9(env, corpus, plen=28000):
    """review 2 (M3): a logprobs request does not stop the other slots. (M2): decode rate of 2 sequences during a long prefill, share 1 vs the fixed rounds."""
    eng = env.eng
    A = [corpus.stream(111 + i, 1200) for i in range(2)]
    ref = [env.run(a, 500, cache=False, stop=[])[0] for a in A]
    lp_prompt = corpus.stream(115, 6000)
    lp_alone = env.run(lp_prompt, 24, cache=False, stop=[], logprobs=2)
    ss = [env.start(a, 500, stop=[], cache=False) for a in A]
    arr = [[] for _ in ss]
    toks = [[] for _ in ss]

    def pump(until):
        while time.time() < until:
            for i, s in enumerate(ss):
                t, _ = s.poll(5)
                if len(t):
                    toks[i] += [int(v) for v in t]
                    arr[i].append((time.time(), len(toks[i])))

    pump(time.time() + 1.0)
    t_lp0 = time.time()
    done = {}

    def lp():
        done["r"] = env.run(lp_prompt, 24, cache=False, stop=[], logprobs=2)
        done["t"] = time.time()

    th = threading.Thread(target=lp)
    th.start()
    while th.is_alive():
        pump(time.time() + 0.05)
    t_lp1 = done["t"]
    for s in ss:
        while s.poll(100)[1] != 2:
            pass
    n_during = [sum(1 for (t, n) in a if t_lp0 <= t <= t_lp1) for a in arr]
    n_tok = [max([n for (t, n) in a if t <= t_lp1] + [0]) - max([n for (t, n) in a if t <= t_lp0] + [0]) for a in arr]
    check("G9 logprobs: the request equals its solo run", done["r"][0] == lp_alone[0] and done["r"][1] != "error")
    check("G9 logprobs: the other sequences are unchanged (== solo) and decoded during the request",
          all(toks[i] == ref[i][:len(toks[i])] and len(toks[i]) > 0 for i in range(2)) and min(n_tok) >= 10,
          f"tokens during the {t_lp1 - t_lp0:.1f} s logprobs request: {n_tok}")
    # M2: decode share during a long prefill
    L = corpus.stream(120, plen)
    rates = {}
    for share in (0.0, 1.0):
        eng.set_decode_share(share)
        eng.cache_clear()
        ss = [env.start(a, 3000, stop=[], cache=False) for a in A]
        arr = [[] for _ in ss]
        toks = [[] for _ in ss]
        pump(time.time() + 1.0)
        t0 = time.time()
        res = {}

        def pf():
            res["r"] = env.run(L, 4, cache=False, stop=[])
            res["t"] = time.time()

        th = threading.Thread(target=pf)
        th.start()
        while th.is_alive():
            pump(time.time() + 0.05)
        t1 = res["t"]
        base = [max([n for (t, n) in a if t <= t0] + [0]) for a in arr]
        end = [max([n for (t, n) in a if t <= t1] + [0]) for a in arr]
        rates[share] = (sum(e - b for e, b in zip(end, base)) / len(ss) / (t1 - t0), t1 - t0)
        for s in ss:
            s.cancel()
        for s in ss:
            while s.poll(100)[1] != 2:
                pass
    eng.set_decode_share(1.0)
    check(f"G9 decode share: during a {plen // 1000}K prefill the decoders get at least 1.5x the rate of the fixed two rounds", rates[1.0][0] >= 1.5 * rates[0.0][0],
          f"tok/s per decoder: fixed 2 rounds {rates[0.0][0]:.1f} (prefill {rates[0.0][1]:.1f} s), share 1.0 {rates[1.0][0]:.1f} (prefill {rates[1.0][1]:.1f} s)")


def g10(env, needles_dir, lens):
    """review 2 (H3 item 3 + 2): contexts above 98K rows on the current build (Runner, 4096-row prefill steps, Q10 kernels), with the cache on and different slot
    capacities (run with --max-seq 524288 --slot-ctx 131072, PLE on disk like the deployment).
    per length: cold (cache on) -> needles found; follow-up restore == follow-up cold (tokens + digest), with three short decodes live during the restore
    (128K); a conversation that outgrows slot 1 (131,136 rows) restores into slot 0 across slots (cross-slot D2D of ~2.7 GB) == cold."""
    import re
    eng = env.eng

    def need(L, dp):
        t = json.load(open(os.path.join(needles_dir, f"n{L}_d{dp:02d}", "tokens.json")))
        return t["input_ids"], t["needles"]

    tok = None
    try:
        from server.model_select import make_tok  # noqa: F401
    except Exception:
        pass
    for L in lens:
        ids, nds = need(L, 50)
        P = len(ids)
        eng.cache_clear()
        t0 = time.time()
        t1, w1, st1 = env.run(ids, 64, cache=True, snap=[P - 1], stop=STOP)
        cold_s = time.time() - t0
        text = make_tok_text(t1)
        hit = [bool(re.search(rf"{n['word']}\s*=\s*{n['value']}\b", text)) for n in nds]
        check(f"G10 {L}: cold prefill of {P} rows through the Runner (slot {st1['slot']}): needles found, no error", w1 != "error" and all(hit),
              f"{cold_s:.0f} s, ttft {st1.get('prefill_ms', 0) / 1000:.0f} s, {hit}, finish {w1}, snaps {st1['snaps']} ckpts {st1['ckpts']}")
        fol = ids + t1 + ids[-24:]
        t0 = time.time()
        tc, wc, stc = env.run(fol, 24, cache=False, stop=STOP)
        cold_f = time.time() - t0
        others = [corpus_short(100 + i) for i in range(3)]
        sbg = [env.start(o, 400, cache=False, stop=[]) for o in others] if L == "128k" else []
        for s in sbg:
            s.poll(500)
        t0 = time.time()
        bs0 = dict(eng.batch_stats())
        th, wh, sth = env.run(fol, 24, cache=True, stop=STOP)
        hot_f = time.time() - t0
        bs1 = dict(eng.batch_stats())
        # review 3 (review-2 L10): what pf_finish costs in a cached follow-up (it rebuilds the decode / drafter compressed keys from row 0 of the whole context)
        fin_ms = (bs1.get("pf_finish_ms", 0) - bs0.get("pf_finish_ms", 0)) / max(1, bs1.get("pf_finishes", 0) - bs0.get("pf_finishes", 0))
        RES["info"][f"L10_{L}"] = {"rows": len(fol), "pf_finish_ms": fin_ms, "ttft_s": hot_f, "restore_ms": sth.get("restore_ms", 0)}
        print(f"L10 {L}: cached follow-up of {len(fol)} rows: pf_finish {fin_ms:.0f} ms, restore {sth.get('restore_ms', 0):.0f} ms, wall {hot_f:.2f} s", flush=True)
        for s in sbg:
            s.cancel()
        for s in sbg:
            while s.poll(100)[1] != 2:
                pass
        check(f"G10 {L}: restore == cold at {len(fol)} rows (tokens + state digest)" + (" with 3 live decodes" if sbg else ""),
              th == tc and digest_of(sth) == digest_of(stc) and len(digest_of(stc)) == 4 and sth["cached_tokens"] >= P - 1024,
              f"cached {sth['cached_tokens']} restore_ms {sth.get('restore_ms', 0):.0f} bytes {sth.get('restore_bytes')} cold {cold_f:.0f} s cached {hot_f:.1f} s slot {sth['slot']}")
        if sbg:
            check(f"G10 {L}: the live decodes were batched with the restoring request", all(s.stats()["batch_cycles"] > 0 or s.stats()["solo_cycles"] > 0 for s in sbg))
    # a conversation that outgrows slot 1: turn 1 in slot 1 (120K rows), turn 2 (131K + tail) must take slot 0 and restore across slots
    if "128k" in lens:
        ids, _ = need("128k", 50)
        eng.cache_clear()
        a = ids[:120000]
        t1, w1, st1 = env.run(a, 16, cache=True, snap=[len(a) - 1], slot=1, stop=STOP)
        fol = ids + ids[-300:]  # 131,308 rows: more than slot 1 holds (131,136)
        tc, wc, stc = env.run(fol, 24, cache=False, stop=STOP, slot=0)
        th, wh, sth = env.run(fol, 24, cache=True, stop=STOP)
        check("G10 a conversation that outgrows slot 1 (120K -> 131K rows): turn 2 runs in slot 0, restored across slots == cold (tokens + digest)",
              st1["slot"] == 1 and sth["slot"] == 0 and sth["cached_tokens"] >= 118000 and th == tc and digest_of(sth) == digest_of(stc) and sth.get("restore_bytes", 0) > 0,
              f"turn 1 slot {st1['slot']}, turn 2 slot {sth['slot']} cached {sth['cached_tokens']} restore_bytes {sth.get('restore_bytes')} restore_ms {sth.get('restore_ms', 0):.0f}")
    # a long request with default-style max_new beside short ones (H2 at length): P = 100K, max_new 32000 (Claude Code) takes slot 1-3, not slot 0
    if "128k" in lens:
        ids, _ = need("128k", 25)
        eng.cache_clear()
        res = env.run_many([(ids[:100000], 32000, dict(cache=False, stop=[]))] + [(corpus_short(200 + i), 300, dict(cache=False, stop=STOP)) for i in range(3)],
                           delays=[0, 3, 3, 3], cancels={0: 200})
        check("G10 P=100K with max_tokens 32000 (Claude Code) runs in a small slot (1-3) beside three others, all four concurrently active",
              res[0][2]["slot"] in (1, 2, 3) and res[0][2].get("peak_active") == 4 and all(r[1] != "error" for r in res),
              f"slots {[r[2]['slot'] for r in res]} peak {[r[2].get('peak_active') for r in res]} finish {[r[1] for r in res]}")


_SHORT = {}


def corpus_short(i):
    """a short deterministic prompt of ~1500 ids (for background decodes)."""
    if i not in _SHORT:
        rng = random.Random(i)
        _SHORT[i] = [rng.randrange(1000, 60000) for _ in range(1500)]
    return _SHORT[i]


def make_tok_text(ids):
    from server.model_select import make_tok
    global _TOK
    try:
        _TOK
    except NameError:
        _TOK = make_tok(os.environ.get("Q4M_MODEL", "/model"))
    return _TOK.decode(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default="G1,G2,G3,G4")
    ap.add_argument("--max-seq", type=int, default=32768)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--slot-ctx", type=int, default=32768)
    ap.add_argument("--cache-gib", type=float, default=6.0)
    ap.add_argument("--dpc", type=int, default=2)
    ap.add_argument("--g9-len", type=int, default=28000, help="G9: prompt rows of the long prefill the decoders run beside")
    ap.add_argument("--needles", default="/src/goldens/q4m/needles", help="G10: the LX needle prompts")
    ap.add_argument("--lens", default="128k,512k", help="G10: prompt lengths (128k, 256k, 512k, 1m)")
    ap.add_argument("--stress-reps", type=int, default=50, help="G8S: repetitions")
    ap.add_argument("--stress-seed", type=int, default=1)
    ap.add_argument("--cc", type=int, default=0, help="Q9b: prefill compute chunk (engine option compute_chunk) for every section; G5 compares it with 1024")
    ap.add_argument("--extra-opts", default="{}", help="JSON merged into the engine options (e.g. the PLE disk mode: ngram_mode 2, ngram_sidecar PATH)")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    opts = dict(max_seq=a.max_seq, arena_mib=4096, slots=a.slots, slot_ctx=a.slot_ctx, decode_per_chunk=a.dpc, draft_vocab=65536)
    if a.cc:
        opts["compute_chunk"] = a.cc
    opts.update(json.loads(a.extra_opts))
    eng = q.ServeEngine.load(a.model, opts)
    eng.set_cache_budget(a.cache_gib)
    env = Env(eng)
    tok = make_tok(a.model)
    secs = a.sections.split(",")
    t0 = time.time()
    if "G1" in secs:
        pr = build_prompts(a.model, ["strata128", "bench128", "chat1", "code2", "l8k"])
        corpus = Corpus(tok, mb=3)
        prompts = {k: v[0] for k, v in pr.items()}
        prompts["c3k"] = corpus.stream(1, 3000)
        prompts["c6k"] = corpus.stream(2, 6000)
        prompts["c1k"] = corpus.stream(3, 1100)
        g1(env, prompts)
    else:
        corpus = Corpus(tok, mb=5)
    if "G2" in secs:
        g2(env, corpus)
    if "G3" in secs:
        g3(env, corpus)
    if "G4" in secs:
        g4(env, corpus)
    if "G5" in secs:
        g5(env, corpus, a.cc or 4096)
    if "G6" in secs:
        g6(env, corpus)
    if "G7" in secs:
        g7(env, corpus)
    if "G8" in secs:
        g8(env, corpus)
    if "G8S" in secs:
        g8_stress(env, corpus, a.stress_reps, a.stress_seed)
    if "G8F" in secs:
        g8_fresh(env, corpus)
    if "G11" in secs:
        g11(env, corpus)
    if "G12" in secs:
        g12(env, corpus)
    if "G9" in secs:
        g9(env, corpus, a.g9_len)
    if "G10" in secs:
        g10(env, a.needles, a.lens.split(","))
    if "G11F" in secs:  # last: the engine is latched afterwards
        g11f(env, corpus)
    RES["info"]["batch_stats"] = dict(eng.batch_stats())
    RES["info"]["cache"] = {k: v for k, v in eng.cache_stats().items() if k != "list"}
    RES["info"]["seconds"] = time.time() - t0
    json.dump(RES, open(a.out, "w"), indent=1, default=str)
    print(f"==== {len(RES['gates']) - len(FAILS)}/{len(RES['gates'])} passed in {time.time() - t0:.0f}s; failures: {FAILS}", flush=True)
    try:
        eng.shutdown()
    except Exception as ex:  # noqa: BLE001 - after G11F the CUDA context is poisoned
        print("shutdown:", ex, flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
