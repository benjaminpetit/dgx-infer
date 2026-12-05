#!/usr/bin/env python3
"""Qwen4 PLE n-gram table offload gates (csrc/engine_q4m/ple_q4m_stage.cpp). GPU; one engine load per process; run inside the GPU window
(tools/ngram_q4m/run_gpu.sh). Two APIs, each in each mode (resident / shadow / disk), results compared bitwise with `compare`:

  --api py     the engine object (_dgxi_q4m.Engine): prefill (logits + recurrent state hashes, chunk 1024 and 8192), greedy spec (K 3 / auto),
               non-spec (fast_generate), seeded sampling, teacher-forced T=1 decode logits, verify logits T = 2..8 (eager and graph), spec across
               position 16384, prefill speed at chunk 8192 / 1024
  --api serve  the server's engine (_dgxi_q4m.ServeEngine): greedy / sampled sessions, logprobs session (T=1 host path), cache restore == cold with
               the state digest, cancel mid-prefill, fault injection (tag flips, a corrupted sidecar page), decode / TTFT speed with a COLD row cache
               (cleared before every rep, distinct prompt windows) and a warm one, memory

`compare A.json B.json` demands: both runs have the done marker, ran every required check, share EXACTLY the same comparison keys (a key in one
run only is a failure), at least --min-keys keys (a compare of two empty runs fails), and every failed check of either run is a failure.
Gates are the arguments' defaults and are not changed after the numbers are seen (decode >= 0.985 cold and warm, prefill 8K >= 0.95, 128K >= 0.98).
"""
import argparse
import hashlib
import json
import os
import statistics
import struct
import sys
import time

import numpy as np

RES = {"checks": [], "data": {}, "speed": {}, "extra": {}, "checks_run": [], "done": False}
FAILS = []
OUT = {"path": ""}
STOP = []  # raw token prompts: no stop ids, every run generates exactly n tokens
EOS = 248044
MASK = (1 << 64) - 1


def dump():
    if OUT["path"]:
        os.makedirs(os.path.dirname(os.path.abspath(OUT["path"])), exist_ok=True)
        json.dump(RES, open(OUT["path"], "w"), indent=1)


def record(name, ok, **info):
    RES["checks"].append(dict(name=name, ok=bool(ok), **info))
    if not ok:
        FAILS.append(name)
    extra = " ".join(f"{k}={v}" for k, v in info.items() if not isinstance(v, (list, dict)))
    print(f"{'PASS' if ok else 'FAIL'} {name} {extra}", flush=True)
    dump()


def note(name, **info):
    RES["checks"].append(dict(name=name, ok=None, **info))
    print(f"INFO {name} " + " ".join(f"{k}={v}" for k, v in info.items() if not isinstance(v, (list, dict))), flush=True)
    dump()


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def put(key, value):
    """Everything compared bitwise by `compare` goes through here (JSON-friendly)."""
    RES["data"][key] = value
    dump()


def put_extra(key, value):
    RES["extra"][key] = value
    dump()


def ng(eng):
    return dict(eng.ngram_stats())


def clear_lru(eng):
    eng.ngram_clear_lru()


def load_prompts(longdir):
    def ids(name):
        return json.load(open(os.path.join(longdir, name, "tokens.json")))["input_ids"]

    l128k = ids("l128k")
    try:
        l8k = ids("l8k")
    except OSError:
        l8k = l128k[:8192]
    return {"short": l128k[:200], "8k": l8k[:8192], "32k": l128k[:32768], "128k": l128k[:128000], "corpus": l128k, "tail": l128k[5000:5200],
            "x16k": l128k[:16384 - 40]}


def window(corpus, n, rep):
    off = (rep * 7919 + 11) % (len(corpus) - n)
    return corpus[off:off + n]


# literal port of the vLLM kernel (tests/ngram_q4m/gen_hash_vectors_q4m.py): the row id of token seq[pos] head `head`, for the fault gates
def row_of(hdr, seq, pos, head=0):
    mult = list(struct.unpack_from("<3q", hdr, 128))
    sizes = list(struct.unpack_from("<16q", hdr, 152))
    offsets = list(struct.unpack_from("<16q", hdr, 280))
    ctx = [seq[pos - 2], seq[pos - 1]]
    crossed = False
    sh = [seq[pos]]
    for shift in (1, 2):
        cand = ctx[2 - shift]
        if crossed:
            cand = EOS
        crossed = crossed or cand == EOS
        sh.append(cand)
    ng_ = 2 if head < 8 else 3
    mixed = 0
    for j in range(ng_):
        mixed ^= (sh[j] * mult[j]) & MASK
    m = mixed - (1 << 64) if mixed >> 63 else mixed
    return m % sizes[head] + offsets[head]


# ------------------------------------------------------------------------------------------------------------ py API checks
def spec_gen(eng, ids, n, k=3, **kw):
    return [int(x) for x in eng.spec_generate(np.asarray(ids, np.int64), k, 0.0, True, True, n, STOP, 1024, **kw)]


def state_hashes(eng):
    out = {}
    for L in (0, 1, 2, 4, 8, 16, 24, 32, 36):
        try:
            hist, S = eng.gdn_state(L)
        except Exception:  # noqa: BLE001  (an attention layer: no recurrent state)
            continue
        out[str(L)] = [sha(np.asarray(hist)), sha(np.asarray(S))]
    return out


def p_prefill(c):
    eng = c.eng
    for name, chunk in (("short", 1024), ("8k", 1024), ("8k", 8192), ("32k", 1024), ("128k", 1024)):
        ids = np.asarray(c.prompts[name], np.int64)
        eng.reset()
        eng.mtp_reset()
        t0 = time.perf_counter()
        h, x4 = eng.prefill(ids, 0, chunk, 1)
        dt = time.perf_counter() - t0
        lg = np.asarray(eng.logits(h))
        st = state_hashes(eng)
        put(f"prefill.{name}.c{chunk}", {"hidden": sha(h), "x4": sha(x4), "logits": sha(lg), "state": st, "top1": int(np.argmax(lg.view(np.uint16).astype(np.int64)))})
        record(f"prefill {name} chunk {chunk}: logits + state", lg.size > 0 and len(st) >= 5, tok_s=round(len(ids) / dt, 1), layers=len(st))
        if c.mode != "resident":
            d = ng(eng)
            record(f"prefill {name} chunk {chunk}: no staging errors", d["err_flagged"] == 0 and d["store"]["err_crc"] == 0 and d["store"]["err_io"] == 0)


def p_greedy(c):
    for name in ("short", "8k", "128k"):
        for k in (3, 0):
            n = 192 if name != "128k" else 96
            out = spec_gen(c.eng, c.prompts[name], n, k)
            put(f"greedy.{name}.k{k}", out)
            record(f"greedy spec {name} K={'auto' if k <= 0 else k}", len(out) >= n - 4, n=len(out))


def p_nonspec(c):
    eng = c.eng
    for name in ("short", "8k"):
        ids = np.asarray(c.prompts[name], np.int64)
        eng.reset()
        eng.mtp_reset()
        h, _ = eng.prefill(ids, 0, 1024, 1)
        t = int(eng.argmax_logits(h)[0])
        eng.fast_begin(True)
        out = [t] + [int(x) for x in eng.fast_generate(t, 191, True)]
        put(f"nonspec.{name}", out)
        sp = spec_gen(eng, c.prompts[name], 192, 0)
        record(f"non-spec greedy {name} (== spec)", out == sp and len(out) == 192, n=len(out))


def p_sampled(c):
    kw = dict(temperature=1.0, top_k=20, top_p=0.95, seed=1234)
    for name in ("short", "8k"):
        a = spec_gen(c.eng, c.prompts[name], 160, 0, **kw)
        b = spec_gen(c.eng, c.prompts[name], 160, 0, **kw)
        put(f"sampled.{name}", a)
        record(f"sampled {name} (seed twice)", a == b and len(a) >= 150, n=len(a))


def p_decode(c):
    """Teacher-forced T=1 decode: logits hash of every step (24 steps) and the recurrent state after the run."""
    eng = c.eng
    tf = c.prompts["corpus"][60000:60032]
    for name in ("short", "8k"):
        eng.reset()
        eng.mtp_reset()
        eng.prefill(np.asarray(c.prompts[name], np.int64), 0, 1024, 1)
        eng.fast_begin(True)
        hs = []
        for i in range(24):
            _, lg = eng.fast_step(int(tf[i]), True, True)
            hs.append(sha(lg))
        put(f"decode.{name}.logits", hs)
        put(f"decode.{name}.state", state_hashes(eng))
        record(f"decode logits {name}", len(set(hs)) == 24, steps=len(hs))


def p_verify(c):
    eng = c.eng
    tf = [int(x) for x in c.prompts["corpus"][70000:70016]]
    n = 0
    for graph in (False, True):
        for T in range(2, 9):
            eng.reset()
            eng.mtp_reset()
            eng.prefill(np.asarray(c.prompts["short"], np.int64), 0, 1024, 1)
            eng.fast_begin(True)
            lg, am, cm, x4 = eng.spec_test_verify(tf[:T], 0, graph, False)
            put(f"verify.T{T}.g{int(graph)}", {"logits": sha(lg), "am": [int(x) for x in am], "c": int(cm), "x4": sha(x4), "state": state_hashes(eng)})
            n += 1
    record("verify logits T=2..8 (eager + graph)", n == 14, runs=n)


def p_cross(c):
    P = c.prompts["x16k"]
    k3 = spec_gen(c.eng, P, 160, 3)
    au = spec_gen(c.eng, P, 160, 0)
    c.eng.reset()
    c.eng.mtp_reset()
    h, _ = c.eng.prefill(np.asarray(P, np.int64), 0, 1024, 1)
    t = int(c.eng.argmax_logits(h)[0])
    c.eng.fast_begin(True)
    ns = [t] + [int(x) for x in c.eng.fast_generate(t, 159, True)]
    put("cross16k.k3", k3)
    put("cross16k.auto", au)
    put("cross16k.nonspec", ns)
    record("cross 16384: spec == non-spec", k3 == ns and au == ns and len(ns) == 160, n=len(ns), end_pos=len(P) + len(ns))


def p_ref(c):
    """The reference path (Engine.forward -> layer_dev -> Engine::ple: host ids, staged in sub-chunks of 2048 rows): 2100 tokens = two sub-chunks."""
    eng = c.eng
    ids = np.asarray(c.prompts["corpus"][20000:22100], np.int64)
    eng.reset()
    eng.mtp_reset()
    h, x4 = eng.forward(ids, 0)
    put("ref.forward", {"hidden": sha(h), "x4": sha(x4), "state": state_hashes(eng)})
    record("reference path forward (2100 tokens)", np.asarray(h).size > 0)
    if c.mode != "resident":
        d = ng(eng)
        record("reference path staged", d["ref_stages"] >= 2 and d["err_flagged"] == 0, ref_stages=d["ref_stages"])


def p_pfspeed(c):
    """Engine.prefill speed as q4m_pf_bench / q4m_mtp_pf_bench measure it: chunk 8192 and 1024, host row cache cleared before every rep."""
    eng = c.eng
    corpus = c.prompts["corpus"]
    eng.reset()
    eng.prefill(np.asarray(corpus[:4096], np.int64), 0, 8192, 1)
    rows = {}
    for n, chunk, reps in ((8192, 8192, 5), (8192, 1024, 5), (131008, 1024, 2)):
        res = []
        for rep in range(reps):
            ids = np.asarray(window(corpus, n, 100 + rep) if n < len(corpus) else corpus[rep * 5003:] + corpus[:rep * 5003], np.int64)
            if hasattr(eng, "ngram_clear_lru") and c.mode != "resident":
                clear_lru(eng)
            eng.reset()
            t0 = time.perf_counter()
            eng.prefill(ids, 0, chunk, 1)
            res.append(len(ids) / (time.perf_counter() - t0))
        rows[f"pf{n}_c{chunk}"] = round(statistics.median(res), 1)
        rows[f"pf{n}_c{chunk}_all"] = [round(x, 1) for x in res]
    RES["speed"].update(rows)
    note("prefill speed", **{k: v for k, v in rows.items() if not isinstance(v, list)})
    if c.mode != "resident":
        d = ng(c.eng)
        put_extra("pfspeed_stats", {k: d[k] for k in ("pf_stages", "pf_prep_hits", "pf_prep_misses", "pf_us_p50", "pf_us_p99")})


# ------------------------------------------------------------------------------------------------------------ serve API checks
def run_sess(eng, ids, n, stop=(), cancel_after=None, **kw):
    s = eng.start(np.asarray(ids, np.int32), n, list(stop), **kw)
    out = []
    t0 = time.perf_counter()
    while True:
        toks, st = s.poll(20)
        out.extend(toks)
        if cancel_after is not None and len(out) >= cancel_after:
            s.cancel()
            cancel_after = None
        if st == 2:
            return out, s.finish_reason, s.error, s.stats(), s, time.perf_counter() - t0


def s_greedy(c):
    for name in ("short", "8k", "128k"):
        for k in (-1, 3):
            n = 192 if name != "128k" else 96
            out, fin, err, st, s, dt = run_sess(c.eng, c.prompts[name], n, spec=True, spec_k=k, use_cache=False)
            put(f"sgreedy.{name}.k{k}", out)
            record(f"session greedy {name} K={'auto' if k < 0 else k}", not err and len(out) >= n - 4, n=len(out), fin=fin, err=err, cycles=st["cycles"])


def s_sampled(c):
    samp = dict(temperature=1.0, top_k=20, top_p=0.95, seed=1234)
    for name in ("short", "8k"):
        out, fin, err, st, s, dt = run_sess(c.eng, c.prompts[name], 160, use_cache=False, **samp)
        out2, *_ = run_sess(c.eng, c.prompts[name], 160, use_cache=False, **samp)
        put(f"ssampled.{name}", out)
        record(f"session sampled {name} (seed twice)", not err and out == out2 and len(out) >= 150, n=len(out))


def s_logprobs(c):
    for name in ("short", "8k"):
        out, fin, err, st, s, dt = run_sess(c.eng, c.prompts[name], 64, logprobs=5, use_cache=False)
        lp, ids, vals = s.logprobs(0)
        lp = np.asarray(lp, np.float32)
        vals = np.asarray(vals, np.float32)
        put(f"logprobs.{name}", {"tokens": out, "lp": sha(lp), "ids": np.asarray(ids, np.int32).tolist(), "vals": sha(vals)})
        record(f"logprobs {name}", not err and len(lp) == len(out) and len(out) > 8, n=len(out), fin=fin)


def s_cache(c):
    """restore == cold, bitwise: tokens and the post-prefill state digest (KV rows of the attention layers and the drafter, GDN state, PLE history)."""
    eng = c.eng
    eng.cache_clear()
    A = c.prompts["8k"]
    B = A + [A[5]] * 3 + c.prompts["tail"][:80]
    out1, *_ = run_sess(eng, A, 16, snap_at=[4096], digest=True)
    out_c, fin, err, st, s, dt = run_sess(eng, B, 64, snap_at=[], digest=True)
    cached = st["cached_tokens"]
    dig_c = st.get("digest")
    out_n, fin2, err2, st2, s2, _ = run_sess(eng, B, 64, use_cache=False, digest=True)
    dig_n = st2.get("digest")
    put("cache.cold_tokens", out_n)
    put("cache.cold_digest", dig_n)
    record("cache restore == cold (tokens + digest)", cached > 0 and out_c == out_n and dig_c == dig_n and dig_n is not None and not err and not err2,
           cached=cached, n=len(out_c), digest_equal=dig_c == dig_n)
    # a long one: the 32K prefix restored from the entry the previous request left
    L = c.prompts["32k"]
    run_sess(eng, L[:30000], 8, snap_at=[16384])
    o1, f1, e1, s1, _, _ = run_sess(eng, L, 32, digest=True)
    o2, f2, e2, s2_, _, _ = run_sess(eng, L, 32, use_cache=False, digest=True)
    put("cache.32k_tokens", o2)
    put("cache.32k_digest", s2_.get("digest"))
    record("cache restore == cold at 32K", s1["cached_tokens"] >= 16384 and o1 == o2 and s1.get("digest") == s2_.get("digest") and not e1 and not e2,
           cached=s1["cached_tokens"])


def s_cancel(c):
    eng = c.eng
    ids = c.prompts["128k"]
    s = eng.start(np.asarray(ids, np.int32), 64, [], use_cache=False)
    t0 = time.perf_counter()
    while s.poll(20)[1] == 0:
        pass
    time.sleep(3.0)
    s.cancel()
    tc = time.perf_counter()
    while s.poll(50)[1] != 2:
        pass
    dt = time.perf_counter() - tc
    record("cancel mid-prefill", s.finish_reason == "cancelled" and dt < 15, fin=s.finish_reason, err=s.error, cancel_to_done_s=round(dt, 2), ran_s=round(tc - t0, 1))
    if c.mode != "resident":
        d = ng(eng)
        record("cancel: no staging errors", d["err_flagged"] == 0 and d["store"]["err_io"] == 0 and d["store"]["err_crc"] == 0)
    out, fin, err, st, s2, _ = run_sess(eng, c.prompts["8k"], 96, use_cache=False)
    put("cancel.after_8k", out)
    record("request after the cancel", not err and len(out) >= 90, n=len(out))


def entries(eng):
    return int(dict(eng.cache_stats()).get("entries", 0))


def s_fault(c):
    """F4: one staged tag flipped once (T=1 step, verify cycle, prefill chunk), and a sidecar with one corrupted page (prefill / spec / T=1):
    the request ends in error, nothing it made stays cached, the flag is counted, and the next request equals the reference."""
    eng = c.eng
    if c.mode == "resident":
        record("fault needs --mode disk or shadow", False)
        return
    P8 = c.prompts["8k"]
    short = c.prompts["short"]
    ref_short, *_ = run_sess(eng, short, 64, use_cache=False)
    ref8, *_ = run_sess(eng, P8, 48, use_cache=False)
    for name, kind, skip, prompt, kw, n, ref in (
        ("tag flip T=1 step", 1, 20, short, dict(logprobs=0), 64, None),
        ("tag flip verify cycle", 2, 3, short, dict(), 64, ref_short),
        ("tag flip prefill chunk 1 (8K, snapshot at 4096)", 3, 1, P8, dict(snap_at=[4096]), 48, ref8),
    ):
        eng.cache_clear()
        base = ng(eng)
        eng.ngram_inject(kind, skip)
        out, fin, err, st, s, dt = run_sess(eng, prompt, n, use_cache=True, **kw)
        d = ng(eng)
        ent = entries(eng)
        record(f"{name}: request ends in error", fin == "error" and "PLE offload check failed" in (err or ""), fin=fin, err=(err or "")[:90], n_streamed=len(out))
        record(f"{name}: flag counted, nothing cached", d["err_flagged"] == base["err_flagged"] + 1 and ent == 0, flagged=d["err_flagged"] - base["err_flagged"], entries=ent)
        eng.ngram_inject(0)
        out2, fin2, err2, *_ = run_sess(eng, prompt, n, use_cache=False, **{k: v for k, v in kw.items() if k == "logprobs"})
        if ref is None:  # T=1 path: compare with a clean T=1 run
            out3, *_ = run_sess(eng, prompt, n, use_cache=False, logprobs=0)
            ref_ = out3
        else:
            ref_ = ref
        record(f"{name}: next request equals the reference", not err2 and out2 == ref_[:len(out2)] and len(out2) >= 8, n=len(out2), err=err2)
    # --- a sidecar with one corrupted page, restored afterwards
    if not c.sidecar_rw:
        record("corrupt page needs the sidecar writable (bind mount rw)", False)
        return
    fd = os.open(c.sidecar, os.O_RDWR)
    hdr = os.pread(fd, 4096, 0)

    def corrupt(row):
        off = 4096 + (row // 31) * 4096 + (row % 31) * 128 + 5
        orig = os.pread(fd, 1, off)
        os.pwrite(fd, bytes([orig[0] ^ 0x5A]), off)
        os.fsync(fd)
        return off, orig

    def restore(off, orig):
        os.pwrite(fd, orig, off)
        os.fsync(fd)

    seq = list(P8) + list(ref8)
    try:
        for name, pos, kw, n in (
            ("corrupt page of a prompt token (prefill chunk 1, snapshot at 4096)", 6000, dict(snap_at=[4096]), 48),
            ("corrupt page of a generated token (spec verify)", len(P8) + 12, dict(snap_at=[]), 48),
            ("corrupt page of a generated token (T=1)", len(P8) + 12, dict(snap_at=[], logprobs=0), 48),
        ):
            eng.cache_clear()
            row = row_of(hdr, seq, pos)
            off, orig = corrupt(row)
            clear_lru(eng)
            base = ng(eng)
            out, fin, err, st, s, dt = run_sess(eng, P8, n, use_cache=True, **kw)
            d = ng(eng)
            ent = entries(eng)
            record(f"{name}: error, CRC reported", fin == "error" and "CRC mismatch" in (err or ""), fin=fin, err=(err or "")[:100], row=row, n_streamed=len(out))
            record(f"{name}: err_crc counted, nothing cached", d["store"]["err_crc"] > base["store"]["err_crc"] and ent == 0, entries=ent)
            restore(off, orig)
            clear_lru(eng)
            out2, fin2, err2, *_ = run_sess(eng, P8, n, use_cache=False)
            record(f"{name}: after the page is restored the request equals the reference", not err2 and out2 == ref8[:len(out2)] and len(out2) >= 8, n=len(out2), err=err2)
    finally:
        os.close(fd)


def s_speed(c):
    """Decode (spec) tok/s and TTFT: the host row cache is cleared before every COLD rep and every rep has its own prompt window, so a rep cannot ride on
    rows an earlier rep read; WARM = the same prompt again with the cache hot. The first cold run is recorded on its own. Prefill tok/s from the TTFT."""
    eng = c.eng
    corpus = c.prompts["corpus"]
    staged = c.mode != "resident"
    run_sess(eng, c.prompts["short"], 64, use_cache=False)  # graphs for the shapes
    rows = {}

    def one(prompt, n, **kw):
        out, fin, err, st, s, dt = run_sess(eng, prompt, n, use_cache=False, **kw)
        if err or len(out) < min(8, n):
            raise RuntimeError(f"speed run failed: fin={fin} err={err} n={len(out)}")
        return max(1, len(out) - 1) / max(1e-9, st["decode_ms"] / 1000.0), st["ttft_ms"], len(prompt) / max(1e-9, st["ttft_ms"] / 1000.0)

    for name, plen, n, reps, kw in (("short", 200, 256, 5, {}), ("8k", 8192, 256, 5, {}), ("128k", 131000, 256, 3, {}),
                                    ("t1_short", 200, 96, 3, dict(logprobs=0)), ("t1_8k", 8192, 64, 3, dict(logprobs=0))):
        cold, warm, ttft = [], [], []
        if staged:
            eng.ngram_reset_stats()
        for rep in range(reps):
            prompt = window(corpus, plen, rep) if plen < len(corpus) else corpus[rep * 5003:] + corpus[:rep * 5003]
            prompt = prompt[:plen]
            if staged:
                clear_lru(eng)
            t, tt, _ = one(prompt, n, **kw)
            cold.append(t)
            ttft.append(tt)
            if name != "128k":
                warm.append(one(prompt, n, **kw)[0])
        rows[name] = {"cold_first": round(cold[0], 2), "cold": round(statistics.median(cold), 2), "warm": round(statistics.median(warm), 2) if warm else None,
                      "cold_all": [round(x, 2) for x in cold], "warm_all": [round(x, 2) for x in warm], "ttft_ms": round(statistics.median(ttft), 1)}
        if staged:
            d = ng(eng)
            put_extra(f"stage.{name}", {"verify_us_p50": d["verify_us_p50"], "verify_us_p99": d["verify_us_p99"], "t1_us_p50": d["t1_us_p50"], "t1_us_p99": d["t1_us_p99"],
                                        "early_rows": d["early_rows"], "early_loops": d["early_loops"], "hit_rate": d["store"]["lru_hits"] / max(1, d["store"]["rows_unique"]),
                                        "fetch_ms_max": d["store"]["max_fetch_ms"], "pf_hits": d["pf_prep_hits"], "pf_misses": d["pf_prep_misses"]})
    pf8, pf8w, pfn = [], [], []
    for rep in range(5):
        prompt = window(corpus, 8192, 100 + rep)
        if staged:
            clear_lru(eng)
        pf8.append(one(prompt, 2)[2])
        pf8w.append(one(prompt, 2)[2])
    rows["prefill_8k_tok_s"] = round(statistics.median(pf8), 1)
    rows["prefill_8k_warm_tok_s"] = round(statistics.median(pf8w), 1)
    for rep in range(6):  # "natural": new prompts back to back, the host row cache NOT cleared
        pfn.append(one(window(corpus, 8192, 300 + rep), 2)[2])
    rows["prefill_8k_natural_tok_s"] = round(statistics.median(pfn[1:]), 1)
    pf128 = []
    for rep in range(3):
        prompt = (corpus[rep * 5003:] + corpus[:rep * 5003])[:128000]
        if staged:
            clear_lru(eng)
        pf128.append(one(prompt, 2)[2])
    rows["prefill_128k_tok_s"] = round(statistics.median(pf128), 1)
    rows["prefill_128k_all"] = [round(x, 1) for x in pf128]
    RES["speed"].update(rows)
    note("speed", **{k: v for k, v in rows.items() if not isinstance(v, (dict, list))}, short=rows["short"], k8=rows["8k"], k128=rows["128k"], t1=rows["t1_short"])


def s_speedq(c):
    """Quick decode A/B (short and 8K prompts, cold and warm, 5 reps): for interleaved resident / disk runs. Also reports the mean host time of a verify staging."""
    eng = c.eng
    corpus = c.prompts["corpus"]
    staged = c.mode != "resident"
    run_sess(eng, c.prompts["short"], 64, use_cache=False)
    rows = {}
    for name, plen, n, reps in (("short", 200, 256, 6), ("8k", 8192, 256, 6)):
        cold, warm = [], []
        if staged:
            eng.ngram_reset_stats()
        for rep in range(reps):
            prompt = window(corpus, plen, rep)
            if staged:
                clear_lru(eng)
            out, fin, err, st, s, dt = run_sess(eng, prompt, n, use_cache=False)
            if err:
                raise RuntimeError(err)
            cold.append(max(1, len(out) - 1) / (st["decode_ms"] / 1000.0))
            out, fin, err, st, s, dt = run_sess(eng, prompt, n, use_cache=False)
            warm.append(max(1, len(out) - 1) / (st["decode_ms"] / 1000.0))
        rows[name] = {"cold": round(statistics.median(cold), 2), "warm": round(statistics.median(warm), 2), "cold_all": [round(x, 2) for x in cold],
                      "warm_all": [round(x, 2) for x in warm]}
        if staged:
            d = ng(eng)
            rows[name]["verify_mean_us"] = round(d["verify_ms"] * 1000.0 / max(1, d["verify_n"]), 1)
            rows[name]["verify_p99_us"] = d["verify_us_p99"]
            rows[name]["early_rows_per_loop"] = round(d["early_rows"] / max(1, d["early_loops"]), 2)
    RES["speed"].update(rows)
    note("speedq", short=rows["short"], k8=rows["8k"])


def s_mem(c):
    """Registered device bytes (the engine's tracker) after warm-up sessions, cudaMemGetInfo free, MemAvailable."""
    import _dgxi_q4m as q

    eng = c.eng
    wids = list(range(1000, 1300))
    for kw in ({}, dict(temperature=1.0, top_k=20, top_p=0.95, seed=1)):
        for k in (-1, 3):
            out, fin, err, *_ = run_sess(eng, wids, 96, spec_k=k, use_cache=False, **kw)
            if err:
                raise RuntimeError(f"warm-up failed: {err}")
    eng.cache_clear()
    mi = {k: int(v) for k, v in dict(eng.mem_info()).items()}
    allocs = list(q.device_allocs(0))
    by = {}
    for tag, b, host in allocs:
        key = tag + (" (pinned host)" if host else "")
        by[key] = by.get(key, 0) + int(b)
    dev = sum(int(b) for _, b, h in allocs if not h)
    pinned = sum(int(b) for _, b, h in allocs if h)
    avail = 0
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            avail = int(line.split()[1]) * 1024
    GiB = 2**30
    d = dict(max_seq=c.max_seq, mode=c.mode, tracked_device_gib=round(dev / GiB, 3), tracked_pinned_host_gib=round(pinned / GiB, 3), mem_available_gib=round(avail / GiB, 3),
             cuda_free_gib=round(mi["free"] / GiB, 3), ple_resident_gib=round(mi.get("ple_resident_bytes", 0) / GiB, 3), ple_host_mib=round(mi.get("ple_host_bytes", 0) / 2**20, 1),
             ple_pinned_mib=round(mi.get("ple_pinned_bytes", 0) / 2**20, 1), ple_device_mib=round(mi.get("ple_device_bytes", 0) / 2**20, 1),
             top_tags={k: round(v / GiB, 3) for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:12]})
    put_extra("mem", d)
    record("memory", True, **{k: v for k, v in d.items() if not isinstance(v, dict)})


PY_CHECKS = {"prefill": p_prefill, "greedy": p_greedy, "nonspec": p_nonspec, "sampled": p_sampled, "decode": p_decode, "verify": p_verify, "cross": p_cross,
             "pfspeed": p_pfspeed, "ref": p_ref}
SERVE_CHECKS = {"sgreedy": s_greedy, "ssampled": s_sampled, "logprobs": s_logprobs, "cache": s_cache, "cancel": s_cancel, "fault": s_fault, "speed": s_speed, "speedq": s_speedq, "mem": s_mem}
DEFAULT = {"py": ["prefill", "greedy", "nonspec", "sampled", "decode", "verify", "cross", "pfspeed"],
           "serve": ["sgreedy", "ssampled", "logprobs", "cache", "cancel", "speed"]}
REQUIRED = {"py": ["prefill", "greedy", "nonspec", "sampled", "decode", "verify", "cross"], "serve": ["sgreedy", "ssampled", "logprobs", "cache", "cancel"]}


class Ctx:
    pass


def cmd_run(a):
    import _dgxi_q4m as q

    OUT["path"] = a.out
    ngram = {}
    if a.mode != "resident":
        if not a.sidecar:
            sys.exit("--sidecar is required with --mode shadow / disk")
        ngram = dict(ngram_mode={"shadow": 1, "disk": 2}[a.mode], ngram_sidecar=a.sidecar, ngram_threads=a.threads, ngram_lru_mib=a.lru_mib, ngram_early=bool(a.early))
    ngram.update(json.loads(a.opts or "{}"))
    c = Ctx()
    c.mode, c.prompts, c.api, c.max_seq = a.mode, load_prompts(a.long), a.api, a.max_seq
    c.sidecar = a.sidecar
    c.sidecar_rw = bool(a.sidecar) and os.access(a.sidecar, os.W_OK)
    t0 = time.time()
    if a.api == "py":
        c.eng = q.Engine(a.model, max_seq=a.max_seq + 64, arena_mib=6144, ngram=ngram)
    else:
        c.eng = q.ServeEngine.load(a.model, dict(max_seq=a.max_seq, **ngram))
        c.eng.set_cache_budget(a.cache_gib)
    RES["opts"] = ngram
    RES["mode"] = a.mode
    RES["api"] = a.api
    mi = dict(c.eng.mem_info())
    note("loaded", mode=a.mode, api=a.api, load_s=round(time.time() - t0), free_gib=round(mi["free"] / 2**30, 2), mem_available_gib=round(mi["mem_available"] / 2**30, 2),
         ple_resident_gib=round(mi.get("ple_resident_bytes", 0) / 2**30, 2), ple_host_mib=round(mi.get("ple_host_bytes", 0) / 2**20), ple_pinned_mib=round(mi.get("ple_pinned_bytes", 0) / 2**20))
    want = {"resident": 0, "shadow": 1, "disk": 2}[a.mode]
    ok = (mi["ple_mode"] == want and (mi["ple_resident_bytes"] > 15 * 2**30) == (a.mode != "disk")
          and (a.mode == "resident" or (mi["ple_pinned_bytes"] > 0 and mi["ple_host_bytes"] > 0)))
    record("mem_info ple fields", ok, ple_mode=mi["ple_mode"], resident_gib=round(mi["ple_resident_bytes"] / 2**30, 2), host_mib=round(mi["ple_host_bytes"] / 2**20),
           pinned_mib=round(mi["ple_pinned_bytes"] / 2**20))
    table = PY_CHECKS if a.api == "py" else SERVE_CHECKS
    checks = a.checks.split(",") if a.checks else list(DEFAULT[a.api])
    if a.mode != "resident" and a.api == "serve" and not a.checks:
        checks = [x for x in checks if x != "speed"] + ["fault", "speed"]
    for name in checks:
        if name not in table:
            sys.exit(f"unknown check {name} for --api {a.api}; known: {','.join(table)}")
        print(f"--- {name}", flush=True)
        t = time.time()
        try:
            table[name](c)
            RES["checks_run"].append(name)
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            record(f"{name}: exception", False, error=f"{type(ex).__name__}: {ex}")
        print(f"--- {name} done in {time.time() - t:.0f} s", flush=True)
    if a.mode != "resident":
        RES["ngram_stats"] = ng(c.eng)
        d = RES["ngram_stats"]
        if a.mode == "shadow":
            record("shadow compared something", d["shadow_bytes_compared"] > 0 and d["shadow_ids_compared"] > 0, bytes_compared=d["shadow_bytes_compared"],
                   ids_compared=d["shadow_ids_compared"], t1=d["t1_stages"], verify=d["verify_stages"], pf=d["pf_stages"], ref=d["ref_stages"])
            record("shadow: 0 byte mismatches, 0 id mismatches, 0 flagged", d["shadow_byte_mismatch"] == 0 and d["shadow_id_mismatch"] == 0 and d["err_flagged"] == 0,
                   byte_mismatch=d["shadow_byte_mismatch"], id_mismatch=d["shadow_id_mismatch"], flagged=d["err_flagged"])
    RES["done"] = True
    dump()
    print("NGRAM CHECK " + ("FAIL: " + ", ".join(FAILS) if FAILS else "PASS"))
    sys.stdout.flush()
    os._exit(1 if FAILS else 0)  # the engine's destructor is not under test here


def cmd_compare(a):
    A, B = json.load(open(a.a)), json.load(open(a.b))
    bad = []

    def fail(msg):
        bad.append(msg)
        print("FAIL:", msg)

    api = A.get("api")
    required = [x for x in a.require.split(",") if x] if a.require else REQUIRED.get(api, [])
    if a.speed_only:
        required, a.min_keys = [], 0
    for tag, run in (("A", A), ("B", B)):
        if not run.get("done"):
            fail(f"run {tag} ({run.get('mode')}) has no done marker: it did not finish")
        if run.get("api") != api:
            fail(f"run {tag} used --api {run.get('api')}, not {api}")
        missing = [r for r in required if r not in run.get("checks_run", [])]
        if missing:
            fail(f"run {tag} ({run.get('mode')}) did not run: {', '.join(missing)}")
        if len(run.get("data", {})) < a.min_keys:
            fail(f"run {tag} ({run.get('mode')}) recorded {len(run.get('data', {}))} comparison keys (< {a.min_keys})")
    ka, kb = set(A["data"]), set(B["data"])
    for k in sorted(ka ^ kb):
        fail(f"key only in {'A' if k in ka else 'B'}: {k}")
    keys = sorted(ka & kb)
    nsame = 0
    for k in keys:
        if A["data"][k] == B["data"][k]:
            nsame += 1
            print(f"same {k}")
            continue
        x, y = A["data"][k], B["data"][k]
        where = ""
        if isinstance(x, list) and isinstance(y, list):
            for i, (p, q_) in enumerate(zip(x, y)):
                if p != q_:
                    where = f" first difference at {i}"
                    break
            else:
                where = f" lengths {len(x)} vs {len(y)}"
        fail(f"DIFF {k}{where}")
    if not keys and not a.speed_only:
        fail("nothing was compared")
    for run, tag in ((A, "A"), (B, "B")):
        for ch in run["checks"]:
            if ch["ok"] is False:
                fail(f"failed check in {tag} ({run.get('mode')}): {ch['name']}")
    sa, sb = A.get("speed") or {}, B.get("speed") or {}
    if not a.no_speed:
        if api == "serve":
            need = ["short", "8k", "t1_short", "t1_8k", "prefill_8k_tok_s", "prefill_128k_tok_s", "128k"]
        else:
            need = ["pf8192_c8192", "pf8192_c1024", "pf131008_c1024"]
        if not sa or not sb or any(f not in sa or f not in sb for f in need):
            fail(f"speed missing in a run (needs {', '.join(need)})")
        elif api == "serve":
            print(f"\nspeed A ({A.get('mode')}) vs B ({B.get('mode')}):  (cold = host row cache cleared before every rep, distinct prompts)")
            for k in ("short", "8k"):
                for kind in ("cold", "warm", "cold_first"):
                    r = sb[k][kind] / sa[k][kind]
                    gate = kind != "cold_first"
                    v = ("ok" if r >= a.decode_gate else "BELOW GATE") if gate else "info"
                    print(f"  decode {k:6s} {kind:10s} {sa[k][kind]:7.2f} -> {sb[k][kind]:7.2f} tok/s  ratio {r:.4f}  (gate {a.decode_gate if gate else '-'})  {v}")
                    if gate and r < a.decode_gate:
                        fail(f"decode {k} {kind} ratio {r:.4f} < {a.decode_gate}")
                print(f"  ttft   {k:6s} {sa[k]['ttft_ms']:7.1f} -> {sb[k]['ttft_ms']:7.1f} ms")
            r = sb["128k"]["cold"] / sa["128k"]["cold"]
            print(f"  decode 128k    cold       {sa['128k']['cold']:7.2f} -> {sb['128k']['cold']:7.2f} tok/s  ratio {r:.4f}  (gate {a.decode_gate})  {'ok' if r >= a.decode_gate else 'BELOW GATE'}")
            if r < a.decode_gate:
                fail(f"decode 128k cold ratio {r:.4f} < {a.decode_gate}")
            for k in ("t1_short", "t1_8k"):
                for kind in ("cold", "warm"):
                    print(f"  T=1 non-spec {k:9s} {kind:5s} {sa[k][kind]:7.2f} -> {sb[k][kind]:7.2f} tok/s  ratio {sb[k][kind] / sa[k][kind]:.4f}  (reported, not gated)")
            for k in ("prefill_8k_natural_tok_s", "prefill_8k_warm_tok_s"):
                if k in sa and k in sb:
                    print(f"  {k:26s} {sa[k]:8.1f} -> {sb[k]:8.1f} tok/s  ratio {sb[k] / sa[k]:.4f}  (reported)")
            for k, gate in (("prefill_8k_tok_s", a.prefill8_gate), ("prefill_128k_tok_s", a.prefill128_gate)):
                r = sb[k] / sa[k]
                print(f"  {k:20s} {sa[k]:8.1f} -> {sb[k]:8.1f} tok/s  ratio {r:.4f}  (gate {gate})  {'ok' if r >= gate else 'BELOW GATE'}")
                if r < gate:
                    fail(f"{k} ratio {r:.4f} < {gate}")
        else:
            for k, gate in (("pf8192_c8192", None), ("pf8192_c1024", a.prefill8_gate), ("pf131008_c1024", a.prefill128_gate)):
                r = sb[k] / sa[k]
                print(f"  engine prefill {k:16s} {sa[k]:8.1f} -> {sb[k]:8.1f} tok/s  ratio {r:.4f}  (gate {gate if gate else 'reported'})")
                if gate and r < gate:
                    fail(f"{k} ratio {r:.4f} < {gate}")
    for run, name in ((A, "A"), (B, "B")):
        ns = run.get("ngram_stats")
        if ns and ns.get("mode"):
            s = ns["store"]
            print(f"\nsidecar reader ({name}): reads {s['reads']}, lru hits {s['lru_hits']}, mean read {s['read_ms'] / max(1, s['reads']):.3f} ms, max fetch {s['max_fetch_ms']:.2f} ms, "
                  f"stage ms {ns['stage_ms']:.1f} (max {ns['stage_ms_max']:.2f}), errors io/crc/short/timeout {s['err_io']}/{s['err_crc']}/{s['err_short']}/{s['err_timeout']}, "
                  f"flagged {ns['err_flagged']}, shadow byte/id mismatches {ns['shadow_byte_mismatch']}/{ns['shadow_id_mismatch']}")
    print(f"\n{nsame} of {len(keys)} keys equal, {len(ka ^ kb)} keys in one run only, {len(bad)} failures")
    print("NGRAM COMPARE " + ("FAIL" if bad else "PASS (bitwise equal)"))
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--api", choices=["py", "serve"], required=True)
    r.add_argument("--mode", choices=["resident", "shadow", "disk"], default="resident")
    r.add_argument("--model", default="/model")
    r.add_argument("--long", default="/goldens/long")
    r.add_argument("--sidecar", default=os.environ.get("DGXI_NGRAM_SIDECAR", ""))
    r.add_argument("--out", required=True)
    r.add_argument("--checks", default="")
    r.add_argument("--max-seq", type=int, default=131072)
    r.add_argument("--threads", type=int, default=128)
    r.add_argument("--lru-mib", type=int, default=128)
    r.add_argument("--early", type=int, default=1)
    r.add_argument("--cache-gib", type=float, default=2.0)
    r.add_argument("--opts", default="{}")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--min-keys", type=int, default=20)
    c.add_argument("--require", default="")
    c.add_argument("--decode-gate", type=float, default=0.985)
    c.add_argument("--prefill8-gate", type=float, default=0.95)
    c.add_argument("--prefill128-gate", type=float, default=0.98)
    c.add_argument("--speed-only", action="store_true")
    c.add_argument("--no-speed", action="store_true")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
