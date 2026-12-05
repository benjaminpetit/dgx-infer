#!/usr/bin/env python3
"""GPU gates of the review fixes (docs/qwen4_review_fixes.md), one engine load through the server's own Q4mEngineHost, GPU lock held by the caller
(tools/q4m_cuda/run_gpu_q8.sh). Run order matters: the last section destroys the CUDA context on purpose.
  L  M6 leaves_update equivalence on a real cache: ~60 requests over families of conversations that share system blocks and grow turn by turn, with
     DGXI_Q4M_LEAVES_CHECK=1 (the engine recomputes the leaves with the original all-pairs std::equal after every change and counts mismatches); the
     cache has to hold both leaf and non-leaf entries; the time of the new path vs the all-pairs reference is reported.
  N  a request that fails in the worker without a sticky CUDA error (an invalid sampling parameter that only the engine checks) must NOT latch.
  F  M1 sticky-error injection (DGXI_Q4M_FAULT_INJECT=1, control job 2: a kernel that writes through an invalid address): the running request finishes,
     the injected job fails, a request queued behind it is failed (not hung), ServeEngine.fatal() reports the sticky error, start() raises
     EngineUnavailable, Q4mEngineHost.ready turns False with the error, health would be 500, and the exit hook fires (DGXI_FATAL_EXIT_S).
usage: q4m_review_gates.py --out FILE [--sections L,N,F] [--model /model] [--max-seq 32768]"""
import argparse
import json
import os
import sys
import threading
import time

os.environ.setdefault("DGXI_Q4M_LEAVES_CHECK", "1")
os.environ.setdefault("DGXI_Q4M_FAULT_INJECT", "1")
os.environ.setdefault("DGXI_FATAL_EXIT_S", "1.5")

sys.path.insert(0, "/src")
sys.path.insert(0, "/src/tools/q4m_cuda")
import numpy as np  # noqa: E402

import q4m_cache_check as cc  # noqa: E402  (Corpus, Env, Conv; its main() only runs as a script)
from server.config import parse_args  # noqa: E402
from server.engine import NotReady  # noqa: E402
from server.engine_q4m import Q4mEngineHost  # noqa: E402
from server.model_select import make_tok  # noqa: E402

check, STOP = cc.check, cc.STOP
FIRED = []


def sec_L(env):
    eng = env.eng
    corp = env.corpus
    # families: a shared system block (the cache entries of one family are prefixes of each other along a conversation, and share the block across
    # conversations), each family has 3 conversations with 3 turns each
    max_non_leaf = 0
    n_req = 0
    convs = []
    for f in range(4):
        sysids = env.sys_turn(corp.stream(5000 + f, 1500))
        for i in range(3):
            c = cc.Conv(env, 100 * f + i, 10, 10)
            c.hist = sysids + env.user_turn(corp.stream(6000 + 10 * f + i, 300))
            convs.append(c)
    for turn in range(3):
        for c in convs:
            r = env.run(c.prompt(), 8)
            n_req += 1
            c.advance(r["toks"], 1100)
            st = eng.cache_stats()
            nl = sum(1 for e in st["list"] if not e["leaf"])
            max_non_leaf = max(max_non_leaf, nl)
            if st["leaves_mismatch"]:
                break
    st = eng.cache_stats()
    n_leaf = sum(1 for e in st["list"] if e["leaf"])
    print(f"L requests={n_req} entries={st['entries']} leaves={n_leaf} max_non_leaf={max_non_leaf} checks={st['leaves_checks']} runs={st['leaves_runs']} "
          f"new={st['leaves_ms']:.3f}ms naive={st['leaves_naive_ms']:.3f}ms", flush=True)
    cc.RES["info"]["L"] = {k: st[k] for k in ("entries", "leaves_checks", "leaves_runs", "leaves_ms", "leaves_naive_ms", "leaves_mismatch")}
    check("L leaves_update == all-pairs reference after every change, real cache", st["leaves_mismatch"] == 0 and st["leaves_checks"] >= 20,
          f"{st['leaves_checks']} checks, {st['leaves_mismatch']} mismatches, {st['entries']} entries")
    check("L the cache held leaf and non-leaf entries", n_leaf >= 1 and max_non_leaf >= 3, f"leaves {n_leaf}, max non-leaf {max_non_leaf}")
    # synthetic scale: many entries -> the old path is O(entries^2 x prompt); time of the new path per run
    per = st["leaves_ms"] / max(1, st["leaves_runs"])
    check("L leaves_update stays cheap per run", per < 5.0, f"{per:.3f} ms per run (all-pairs reference {st['leaves_naive_ms'] / max(1, st['leaves_checks']):.3f} ms)")


def sec_N(env):
    eng = env.eng
    ids = env.corpus.stream(9, 700)
    s = eng.start(np.asarray(ids, np.int32), 8, STOP, temperature=0.7, presence_penalty=float("inf"), seed=1)
    r = env.wait(s)
    check("N a worker-side non-sticky failure finishes with an error", r["fin"] == "error" and "penalties must be finite" in r["err"], f"{r['fin']!r} {r['err']!r}")
    check("N ... and does not latch the engine", eng.fatal() == "", repr(eng.fatal()))
    r2 = env.run(ids, 8)
    check("N the next request is served", r2["fin"] in ("stop", "length") and len(r2["toks"]) > 0, f"{r2['fin']} n={len(r2['toks'])}")


def sec_F(env, host):
    eng = env.eng
    ids = env.corpus.stream(11, 6000)
    a = eng.start(np.asarray(ids, np.int32), 64, STOP, use_cache=False)  # running
    box = {}
    th = threading.Thread(target=lambda: box.update(msg=eng.fault_inject()))  # control job 2, queued behind a; returns the error text when it ran
    th.start()
    time.sleep(0.5)
    b = eng.start(np.asarray(ids[:700], np.int32), 8, STOP)  # queued behind the injection: must be failed by the latch, not hang
    th.join(120)
    msg = box.get("msg", "")
    check("F the injected job fails with a CUDA error", "illegal memory access" in msg or "CUDA error" in msg, msg[:160])
    rb = env.wait(b)
    check("F a request queued behind the injection is failed, not hung", rb["fin"] == "error" and "the engine failed" in rb["err"], f"{rb['fin']!r} {rb['err'][:120]!r}")
    r = env.wait(a)
    check("F the request running before the injection finished normally", r["fin"] in ("stop", "length") and len(r["toks"]) > 0, f"{r['fin']} n={len(r['toks'])}")
    f = eng.fatal()
    check("F fatal() reports the sticky error", "sticky CUDA error" in f, f[:200])
    try:
        eng.start(np.asarray(ids[:500], np.int32), 8, STOP)
        check("F start() after the latch raises EngineUnavailable", False, "no exception")
    except RuntimeError as ex:
        check("F start() after the latch raises EngineUnavailable", type(ex).__name__ == "EngineUnavailable", f"{type(ex).__name__}: {ex}")
    check("F depth() is 0 (the queue is drained)", eng.depth() == 0, str(eng.depth()))
    t0 = time.time()
    while host.ready and time.time() - t0 < 5:
        time.sleep(0.1)
    check("F the host is not ready any more (health 500)", not host.ready and host.error and "fatal engine error" in host.error, str(host.error)[:160])
    try:
        host.start(ids[:500], 8, STOP, {})
        check("F host.start raises NotReady (HTTP 503 / 529)", False, "no exception")
    except NotReady as ex:
        check("F host.start raises NotReady (HTTP 503 / 529)", True, str(ex)[:120])
    t0 = time.time()
    while not FIRED and time.time() - t0 < 10:
        time.sleep(0.1)
    check("F the exit hook fired once (the container restarts)", len(FIRED) == 1, str(FIRED))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default="L,N,F")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--max-seq", type=int, default=32768)
    ap.add_argument("--cache-gib", type=float, default=12.0)
    args = ap.parse_args()
    Q4mEngineHost._exit_now = staticmethod(lambda: FIRED.append(time.time()))  # the real one is os._exit(70)
    tok = make_tok(args.model)
    corpus = cc.Corpus(tok, mb=2)
    cfg = parse_args(["--model", args.model, "--max-seq", str(args.max_seq), "--cache-gib", str(args.cache_gib)])
    t0 = time.time()
    host = Q4mEngineHost(cfg, None)
    while not (host.ready or host.error):
        time.sleep(1)
    if not host.ready:
        raise SystemExit(f"load failed: {host.error}")
    print(f"host ready after {time.time() - t0:.0f}s (warm-up incl. all K)", flush=True)
    env = cc.Env(host.eng, tok, corpus)
    host.eng.set_cache_verify(False)
    for name in args.sections.split(","):
        print(f"==== section {name}", flush=True)
        {"L": lambda: sec_L(env), "N": lambda: sec_N(env), "F": lambda: sec_F(env, host)}[name]()
        json.dump(cc.RES, open(args.out, "w"), indent=1)
    cc.RES["fails"] = cc.FAILS
    json.dump(cc.RES, open(args.out, "w"), indent=1)
    print("FAILS:", cc.FAILS, flush=True)
    sys.stdout.flush()
    os._exit(1 if cc.FAILS else 0)  # after the injection the context is poisoned: no orderly engine shutdown


if __name__ == "__main__":
    main()
