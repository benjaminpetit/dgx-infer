#!/usr/bin/env python3
"""Q7 engine-level gates of the serving Runner (csrc/engine_q4m/session.cpp), no HTTP. Two modes (two processes: one model in memory at a time):
  ref   : the in-engine reference. _dgxi_q4m.Engine.spec_generate (auto-K, draft vocabulary 65536, stop 248046 / 248044, chunk 1024, greedy) on the
          prompts, then the cold run of the follow-up prompts (previous prompt + its output + a suffix). Writes JSON.
  serve : _dgxi_q4m.ServeEngine (Runner / Session): the same prompts; G1 token ids == ref; G2 follow-up with the prefix checkpoint (cached_tokens > 0)
          == ref cold == Runner cold (checkpoint dropped by an unrelated request); cancel during prefill / decode; bad requests; sampled determinism.
usage: q4m_serve_check.py ref|serve --prompts FILE --out FILE [--ref FILE] [--max-seq 131072] [--n 160]"""
import argparse
import json
import sys
import time

import numpy as np

import _dgxi_q4m as q

STOP = [248046, 248044]


def run_session(eng, ids, n, **kw):
    s = eng.start(np.asarray(ids, np.int32), n, STOP, spec=True, spec_k=-1, **kw)
    toks, t0, first = [], time.time(), None
    while True:
        out, st = s.poll(200)
        if out and first is None:
            first = time.time() - t0
        toks += list(out)
        if st == 2:
            break
    return toks, s.finish_reason, s.error, s.stats(), first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "serve"])
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--max-seq", type=int, default=131072)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--names", default="")
    a = ap.parse_args()
    prompts = json.load(open(a.prompts))
    if a.names:
        prompts = {k: v for k, v in prompts.items() if k in a.names.split(",")}
    res = {"n": a.n}
    if a.mode == "ref":
        sys.path.insert(0, "/src")
        from server.model_select import make_tok
        TAIL = [int(x) for x in make_tok(a.model).encode_chat("\n<|im_start|>user\nNow summarize your previous answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n")]
        res["tail"] = TAIL
        e = q.Engine(a.model, max_seq=a.max_seq + 64)
        res["ref"] = {}

        def gen(p):
            return [int(x) for x in e.spec_generate(np.asarray(p, np.int64), k=-1, tau=0.0, graph=True, pdl=True, max_new=a.n, stop=STOP, chunk=1024)]

        for name, p in prompts.items():
            t0 = time.time()
            res["ref"][name] = gen(p)
            print(name, len(p), len(res["ref"][name]), f"{time.time() - t0:.1f}s", flush=True)
        res["followup_prompts"], res["followup_ref"] = {}, {}
        for name, p in prompts.items():
            if len(p) > 1100:  # a checkpoint exists only for prompts longer than one chunk
                fp = list(p) + res["ref"][name] + TAIL
                res["followup_prompts"][name] = fp
                res["followup_ref"][name] = gen(fp)
                print("followup", name, len(fp), len(res["followup_ref"][name]), flush=True)
        json.dump(res, open(a.out, "w"))
        return
    ref = json.load(open(a.ref))
    e = q.ServeEngine.load(a.model, {"max_seq": a.max_seq})
    e.set_cache_budget(2.0)
    fails = []

    def check(tag, ok, info=""):
        print(("PASS " if ok else "FAIL ") + tag, info, flush=True)
        res.setdefault("gates", {})[tag] = bool(ok)
        if not ok:
            fails.append(tag)

    e.check_memory(2.0)
    print("mem", e.mem_info(), flush=True)
    for name, p in prompts.items():  # G1: cold greedy == in-engine spec_generate
        e.cache_clear()
        toks, fr, err, st, first = run_session(e, p, a.n)
        check(f"G1 cold {name}", toks == ref["ref"][name], f"P={len(p)} n={len(toks)} {fr} {err} ttft={first:.2f}s cached={st['cached_tokens']} "
              f"tok/s={(st['completion_tokens'] - 1) / max(st['decode_ms'], 1e-9) * 1000:.1f} tpc={st['emitted'] / max(st['cycles'], 1):.2f}")
        res.setdefault("cold_stats", {})[name] = {"P": len(p), "ttft": first, "prefill_ms": st["prefill_ms"], "decode_ms": st["decode_ms"], "n": st["completion_tokens"]}
    for name, fp in ref["followup_prompts"].items():  # G2: prefix reuse
        p = prompts[name]
        e.cache_clear()
        run_session(e, p, a.n)
        toks, fr, err, st, first = run_session(e, fp, a.n)
        check(f"G2 reuse {name} == cold ref", toks == ref["followup_ref"][name] and st["cached_tokens"] > 0,
              f"P={len(fp)} cached={st['cached_tokens']} ttft={first:.2f}s restore={st['restore_ms']:.1f}ms prefill={st['prefill_ms']:.0f}ms")
        res.setdefault("reuse_stats", {})[name] = {"P": len(fp), "ttft": first, "cached": st["cached_tokens"], "prefill_ms": st["prefill_ms"]}
        toks2, _, _, st2, first2 = run_session(e, fp, a.n)  # the same prompt again: the checkpoint now covers a longer prefix
        check(f"G2 repeat {name}", toks2 == ref["followup_ref"][name] and st2["cached_tokens"] > 0,
              f"cached={st2['cached_tokens']} ttft={first2:.2f}s")
        run_session(e, [5, 6, 7, 8, 9, 10], 8)  # Q8: an unrelated request no longer evicts the conversation: the same prompt still hits and equals the reference
        toks4, _, _, st4, first4 = run_session(e, fp, a.n)
        check(f"G2 hit-after-unrelated {name}", toks4 == ref["followup_ref"][name] and st4["cached_tokens"] > 0, f"cached={st4['cached_tokens']} ttft={first4:.2f}s")
        e.cache_clear()  # the cold run now needs an explicit drop of every entry
        toks3, _, _, st3, first3 = run_session(e, fp, a.n)
        check(f"G2 cold-after-clear {name}", toks3 == ref["followup_ref"][name] and st3["cached_tokens"] == 0, f"cached={st3['cached_tokens']} ttft={first3:.2f}s")
        res["reuse_stats"][name]["cold_ttft"] = first3
    big = max(prompts.values(), key=len)  # G3: cancel
    s = e.start(np.asarray(big, np.int32), 64, STOP, spec=True, spec_k=-1)
    time.sleep(0.4)
    t0 = time.time()
    s.cancel()
    while s.poll(100)[1] != 2:
        pass
    check("G3 cancel in prefill", s.finish_reason == "cancelled" and time.time() - t0 < 3.0, f"{s.finish_reason} after {time.time() - t0:.2f}s (P={len(big)})")
    nm = next(iter(prompts))
    s = e.start(np.asarray(prompts[nm], np.int32), 4000, STOP, spec=True, spec_k=-1)
    got = 0
    while got < 20:
        got += len(s.poll(100)[0])
    s.cancel()
    while s.poll(100)[1] != 2:
        pass
    check("G3 cancel in decode", s.finish_reason == "cancelled", s.finish_reason)
    e.cache_clear()
    toks, *_ = run_session(e, prompts[nm], a.n)
    check("G3 after cancels == ref", toks == ref["ref"][nm])
    for tag, fn in (("empty", lambda: e.start(np.asarray([], np.int32), 8)), ("one token", lambda: e.start(np.asarray([5], np.int32), 8)),  # G4: bad requests
                    ("id range", lambda: e.start(np.asarray([1, 2, 99999999], np.int32), 8)), ("max_new 0", lambda: e.start(np.asarray([1, 2, 3], np.int32), 0)),
                    ("17 stops", lambda: e.start(np.asarray([1, 2, 3], np.int32), 8, list(range(17)))),
                    ("logprobs 21", lambda: e.start(np.asarray([1, 2, 3], np.int32), 8, logprobs=21)),
                    ("too long", lambda: e.start(np.zeros(a.max_seq + 100, np.int32), 8))):
        try:
            fn()
            check(f"G4 bad {tag}", False, "no error")
        except RuntimeError as ex:
            check(f"G4 bad {tag}", True, str(ex)[:60])
    toks, *_ = run_session(e, prompts[nm], a.n)
    check("G4 still ok after bad requests", toks == ref["ref"][nm])
    kw = dict(temperature=0.8, top_k=20, top_p=0.95)  # G5: sampled
    sa = run_session(e, prompts[nm], 64, seed=7, **kw)[0]
    sb = run_session(e, prompts[nm], 64, seed=7, **kw)[0]
    sc = run_session(e, prompts[nm], 64, seed=8, **kw)[0]
    check("G5 sampled seed", sa == sb and sa != sc, f"{len(sa)} {len(sc)}")
    s1 = e.start(np.asarray(prompts[nm], np.int32), 64, STOP)  # G6: FIFO
    s2 = e.start(np.asarray(prompts[nm], np.int32), 8, STOP)
    check("G6 depth", e.depth() == 2, str(e.depth()))
    while s1.poll(50)[1] != 2:
        pass
    done1 = s2.stats()["completion_tokens"]
    while s2.poll(50)[1] != 2:
        pass
    check("G6 fifo (s2 produced nothing before s1 finished)", done1 <= 1, str(done1))
    check("G6 drained", e.depth() == 0)
    s = e.start(np.asarray(prompts[nm], np.int32), 40, STOP, logprobs=3)  # G7: the logprobs (host logits) path: same greedy tokens, chosen == top 1
    toks = []
    while True:
        out, st = s.poll(200)
        toks += list(out)
        if st == 2:
            break
    lp, ids, vals = s.logprobs(0)
    good = len(lp) == len(toks) == 40 and all(len(i) == 3 and i[0] == t and abs(v[0] - l) < 1e-6 and l <= 0 and v == sorted(v, reverse=True)
                                              for t, l, i, v in zip(toks, lp, ids, vals))
    check("G7 logprobs path: tokens == ref prefix, chosen == top 1", good and toks == ref["ref"][nm][:40], f"{s.finish_reason} {toks[:4]} lp0={lp[0]:.3f}")
    toks, *_ = run_session(e, prompts[nm], a.n)
    check("G7 spec path unaffected after the logprobs request", toks == ref["ref"][nm])
    res["fails"] = fails
    json.dump(res, open(a.out, "w"), indent=1)
    print("FAILS:", fails)
    e.shutdown()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
