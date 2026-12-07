#!/usr/bin/env python3
"""Q8 gates of the multi-entry prefix cache (csrc/engine_q4m/session.cpp, state_snap_q4m.cpp), engine level, one process (one engine load, GPU lock held by the
caller: tools/q4m_cuda/run_gpu_q8.sh). Token-id prompts built from the Python stdlib sources through the model's tokenizer; every "cold" reference is the same
engine with use_cache=False (the cold prefill on the same chunk grid), compared on the generated tokens AND on a state digest taken right after the prefill
(position-weighted checksums of the KV rows of the 10 attention layers and the drafter, the GDN conv history + state, the PLE history).
Sections (--sections A,B,C,D,E,F):
  A  restore == cold, bitwise, at 8K / 32K / 64K / 128K (newest entry) and from a checkpoint / system entry of a sibling conversation
  B  side requests: main conversation A (about 60K), 3 unrelated side requests, then A's next turn: hit and equal to cold
  C  Claude-Code-shaped replay: one main conversation (system + tools block of 12K, growing) plus side requests (title, classifier, sub-agent sharing the
     main system block, a compaction-style request), hit rate on the main turns
  D  cancel during a long prefill keeps the cache consistent (other conversation still hits == cold; the retry restores the checkpoint == cold)
  E  300-request soak under a small budget: bytes <= budget at every request, tracked allocations == the cache's own counters, MemAvailable floor,
     snapshot-sourced greedy outputs == cold
  F  time to first token of cached follow-ups at 32K and 100K (cold for reference), verify off
usage: q4m_cache_check.py --out FILE [--sections A,B,...] [--model /model] [--max-seq 131072]"""
import argparse
import copy
import glob
import json
import os
import random
import sys
import sysconfig
import threading
import time

import numpy as np

sys.path.insert(0, "/src")
import _dgxi_q4m as q  # noqa: E402
from server.model_select import make_tok  # noqa: E402

STOP = [248046, 248044]
GIB = 1 << 30
RES = {"gates": {}, "info": {}}
FAILS = []


def check(tag, ok, info=""):
    print(("PASS " if ok else "FAIL ") + tag, info, flush=True)
    RES["gates"][tag] = {"ok": bool(ok), "info": info}
    if not ok:
        FAILS.append(tag)


def dev_bytes(st):
    """Device bytes the cache counts: st["bytes"] includes the entries' host memory since review 3 (L6); the tracked allocations are device only."""
    return st["bytes"] - st.get("entry_host_bytes", 0)


def mem_available():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


class Corpus:
    def __init__(self, tok, mb=5):
        files = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "**", "*.py"), recursive=True))
        random.Random(1234).shuffle(files)
        self.arrs, total = [], 0
        for f in files:
            try:
                t = open(f, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            if len(t) < 3000:
                continue
            self.arrs.append(np.asarray(tok.encode(t), np.int32))
            total += len(t)
            if total > mb << 20:
                break
        print(f"corpus: {len(self.arrs)} files, {sum(len(a) for a in self.arrs)} tokens", flush=True)

    def stream(self, seed, n):
        rng = random.Random(seed)
        out, have = [], 0
        while have < n:
            a = self.arrs[rng.randrange(len(self.arrs))]
            s = rng.randrange(0, max(1, len(a) - 300))
            k = min(rng.randrange(300, 3000), n - have)
            out.append(a[s:s + k])
            have += len(out[-1])
        return [int(x) for x in np.concatenate(out)[:n]]


class Env:
    def __init__(self, eng, tok, corpus):
        self.eng, self.tok, self.corpus = eng, tok, corpus
        self.im_start = tok.token_to_id("<|im_start|>")
        self.T = lambda s: [int(x) for x in tok.encode_chat(s)]
        self.GEN = self.T("<|im_start|>assistant\n<think>\n")
        self.END = self.T("<|im_end|>\n")

    def sys_turn(self, ids):
        return self.T("<|im_start|>system\n") + ids + self.END

    def user_turn(self, ids):
        return self.T("<|im_start|>user\n") + ids + self.END

    def run(self, ids, n, snap=True, wait=True, **kw):
        sn = self.tok.snap_points(ids, self.im_start) if snap else []
        s = self.eng.start(np.asarray(ids, np.int32), n, STOP, spec=True, spec_k=-1, snap_at=sn, **kw)
        if not wait:
            return s
        return self.wait(s)

    def wait(self, s):
        toks, t0 = [], time.time()
        while True:
            out, st = s.poll(200)
            toks += list(out)
            if st == 2:
                break
        stt = s.stats()
        return {"toks": toks, "st": stt, "fin": s.finish_reason, "err": s.error, "wall": time.time() - t0, "cached": stt["cached_tokens"],
                "ttft": stt["ttft_ms"], "digest": stt.get("digest")}


class Conv:
    """A conversation as the server renders it for Claude Code: system + tools block, a user turn, then (model output, tool result) pairs."""

    def __init__(self, env, seed, sys_len, user_len):
        self.env, self.seed, self.k = env, seed, 0
        self.hist = env.sys_turn(env.corpus.stream(seed * 1000 + 1, sys_len)) + env.user_turn(env.corpus.stream(seed * 1000 + 2, user_len))
        self.sys_len = len(env.sys_turn(env.corpus.stream(seed * 1000 + 1, 4))) - 4 + sys_len

    def prompt(self):
        return self.hist + self.env.GEN

    def advance(self, out, tool_len):
        out = [t for t in out if t not in STOP]
        self.k += 1
        self.hist = self.hist + self.env.GEN + out + self.env.END + self.env.user_turn(self.env.corpus.stream(self.seed * 1000 + 10 + self.k, tool_len))


def expect_boundary(prev_prompt_len):
    return (prev_prompt_len - 1) // 1024 * 1024  # the snapshot the previous turn took at the end of its prompt


def stat_line(r):
    s = r["st"]
    return (f"P={s['prompt_tokens']} cached={s['cached_tokens']} ttft={s['ttft_ms']:.0f}ms prefill={s['prefill_ms']:.0f}ms restore={s['restore_ms']:.1f}ms "
            f"restore_mb={s['restore_bytes'] / 2**20:.0f} cow_mb={s['cow_bytes'] / 2**20:.0f} snaps={s['snaps']} ckpts={s['ckpts']}")


def equal_cold(env, tag, ids, n, expect_cached_min, expect_cached_exact=None, **kw):
    """The request with the cache (a hit expected), then the same request cold: tokens and the post-prefill state digest must be identical."""
    rc = env.run(ids, n, digest=True, **kw)
    rcold = env.run(ids, n, digest=True, use_cache=False, **kw)
    ok = (rc["toks"] == rcold["toks"] and rc["digest"] == rcold["digest"] and rc["fin"] == rcold["fin"] and rc["err"] == "" and rcold["cached"] == 0
          and rc["cached"] >= expect_cached_min and (expect_cached_exact is None or rc["cached"] == expect_cached_exact) and len(rc["toks"]) > 0)
    check(tag, ok, f"{stat_line(rc)} | cold ttft={rcold['ttft']:.0f}ms n={len(rc['toks'])} digest {'==' if rc['digest'] == rcold['digest'] else '!='} "
          f"tokens {'==' if rc['toks'] == rcold['toks'] else '!='}")
    return rc, rcold


# ------------------------------------------------------------------------------------------------------------------------------ A
def sec_A(env, lens):
    for L in lens:
        env.eng.cache_clear()
        sys_len = 2500 if L < 16384 else 12000
        c = Conv(env, 100 + L // 1024, sys_len, L - 1150 - sys_len - 40)
        p1 = c.prompt()
        r1 = env.run(p1, 40)
        print(f"A{L} turn 1 {stat_line(r1)} wall={r1['wall']:.1f}s", flush=True)
        c.advance(r1["toks"], 1100)
        fp = c.prompt()
        exp = expect_boundary(len(p1))
        equal_cold(env, f"A restore == cold @{L // 1024}K newest entry (P={len(fp)})", fp, 64, exp)
        lst = env.eng.cache_stats()["list"]
        rows = sorted(e["rows"] for e in lst)
        print(f"A{L} entries {rows}", flush=True)
        # a sibling conversation that shares only a prefix: restore from an older entry (a checkpoint when one exists, else the system entry), the rest differs
        older = [r for r in rows if r < exp]
        if older:
            K = older[-1]
            sib = fp[:K + 1] + env.corpus.stream(777 + L, 2500) + env.END + env.GEN
            kind = "checkpoint" if K > sys_len + 2048 else "system"
            equal_cold(env, f"A sibling restore == cold @{L // 1024}K from the {kind} entry at {K}", sib, 48, K, K)
    RES["info"]["A_entries_last"] = env.eng.cache_stats()["list"]


# ------------------------------------------------------------------------------------------------------------------------------ B
def sec_B(env, a_len=59000):
    env.eng.cache_clear()
    c = Conv(env, 201, 12000, a_len - 12000 - 80)
    a1 = c.prompt()
    r1 = env.run(a1, 48)
    print(f"B A1 {stat_line(r1)} wall={r1['wall']:.1f}s", flush=True)
    sides = [
        ("side 1 (1.9K, unrelated)", env.sys_turn(env.corpus.stream(301, 700)) + env.user_turn(env.corpus.stream(302, 1100)) + env.GEN),
        ("side 2 (19.5K, unrelated)", env.sys_turn(env.corpus.stream(303, 4000)) + env.user_turn(env.corpus.stream(304, 15400)) + env.GEN),
        ("side 3 (A's first 32K + a different tail)", None),
    ]
    sides[2] = (sides[2][0], a1[:32000] + env.corpus.stream(305, 1000) + env.END + env.GEN)
    stb = env.eng.cache_stats()
    for name, ids in sides:
        r = env.run(ids, 24)
        print(f"B {name} {stat_line(r)}", flush=True)
    sta = env.eng.cache_stats()
    c.advance(r1["toks"], 1100)
    a2 = c.prompt()
    exp = expect_boundary(len(a1))
    rc, rcold = equal_cold(env, f"B A2 after 3 side requests == cold and hits (P={len(a2)})", a2, 64, exp)
    sta2 = env.eng.cache_stats()
    full = exp * sta2["page_bytes"] // 64
    check("B the restore copied back only the overwritten pages", 0 < rc["st"]["restore_bytes"] < full,
          f"restored {rc['st']['restore_bytes'] / 2**20:.0f} MB, a full copy would be {full / 2**20:.0f} MB; copy-on-write during the 3 side requests "
          f"{(sta['cow_bytes'] - stb['cow_bytes']) / 2**20:.0f} MB")
    RES["info"]["B"] = {"a1": len(a1), "a2": len(a2), "cached": rc["cached"], "ttft_cached_ms": rc["ttft"], "ttft_cold_ms": rcold["ttft"],
                        "restore_ms": rc["st"]["restore_ms"], "restore_bytes": rc["st"]["restore_bytes"], "stats_after": {k: v for k, v in sta2.items() if k != "list"}}


# ------------------------------------------------------------------------------------------------------------------------------ C
def sec_C(env, turns=30, start=12000):
    env.eng.cache_clear()
    eng, cp = env.eng, env.corpus
    main = Conv(env, 401, start, 600)
    sys_ids = main.hist[:len(env.sys_turn(cp.stream(401 * 1000 + 1, start)))]
    rng = random.Random(55)
    hits, mains, rows = 0, 0, []
    prev_len = None
    n_side = 0
    for turn in range(turns):
        # side requests before the main turn (Claude Code issues title / classifier / sub-agent requests between turns)
        kinds = ["title", "classify"] if turn % 3 else ["title", "subagent"]
        if turn and turn % 8 == 0:
            kinds.append("compact")
        if turn and turn % 5 == 0:
            kinds.append("classify")
        rng.shuffle(kinds)
        for kd in kinds:
            if kd == "title":  # a short fixed system prompt + the first user message of the main conversation, different every time
                ids = env.sys_turn(cp.stream(901, 600)) + env.user_turn(cp.stream(910 + turn, 400)) + env.GEN
                n = 24
            elif kd == "classify":
                ids = env.sys_turn(cp.stream(902 + turn % 3, 1500)) + env.user_turn(cp.stream(930 + turn, rng.randrange(800, 2500))) + env.GEN
                n = 16
            elif kd == "subagent":  # shares the main system + tools block, different task
                ids = sys_ids + env.user_turn(cp.stream(950 + turn, 2500)) + env.GEN
                n = 48
            else:  # compaction-style: the main history again, a different final instruction
                ids = main.hist + env.END + env.user_turn(cp.stream(970 + turn, 300)) + env.GEN
                n = 64
            r = env.run(ids, n)
            n_side += 1
            rows.append({"turn": turn, "kind": kd, "P": len(ids), "cached": r["cached"], "ttft": r["ttft"]})
        p = main.prompt()
        r = env.run(p, 96)
        exp = expect_boundary(prev_len) if prev_len else 0
        hit = r["cached"] >= exp and (turn == 0 or r["cached"] > 0)
        if turn > 0:
            mains += 1
            hits += int(hit)
        rows.append({"turn": turn, "kind": "MAIN", "P": len(p), "cached": r["cached"], "expected": exp, "hit": bool(hit), "ttft": r["ttft"], "prefill": r["st"]["prefill_ms"],
                     "restore_ms": r["st"]["restore_ms"], "restore_mb": r["st"]["restore_bytes"] / 2**20, "n": len(r["toks"])})
        print(f"C turn {turn:2d} MAIN P={len(p)} cached={r['cached']} (expected >= {exp}) hit={hit} ttft={r['ttft']:.0f}ms restore_mb={r['st']['restore_bytes'] / 2**20:.0f} "
              f"after {len(kinds)} side requests", flush=True)
        prev_len = len(p)
        main.advance(r["toks"], rng.randrange(900, 2200))
    st = eng.cache_stats()
    check(f"C replay: hit rate on main turns >= 90% ({hits} / {mains})", mains > 0 and hits / mains >= 0.9, f"{100.0 * hits / max(1, mains):.1f}% over {mains} main turns, {n_side} side requests, "
          f"final P={prev_len}; cache {st['entries']} entries, {st['bytes'] / 2**20:.0f} MB, cow {st['cow_bytes'] / 2**20:.0f} MB, restore {st['restore_bytes'] / 2**20:.0f} MB, "
          f"evictions {st['evictions']} protect_drops {st['protect_drops']} invalidated {st['invalidated']}")
    sub = [x for x in rows if x["kind"] == "subagent"]
    check("C the sub-agent requests restore the shared system / tools snapshot", all(x["cached"] >= start // 1024 * 1024 - 1024 for x in sub[1:]) and len(sub) > 1,
          f"{[(x['P'], x['cached']) for x in sub]}")
    final = main.prompt()
    equal_cold(env, f"C last main turn after the replay == cold (P={len(final)})", final, 48, expect_boundary(prev_len) if prev_len else 0)
    RES["info"]["C"] = {"rows": rows, "hit_rate": hits / max(1, mains), "stats": {k: v for k, v in st.items() if k != "list"}}


# ------------------------------------------------------------------------------------------------------------------------------ D
def sec_D(env):
    eng = env.eng
    eng.cache_clear()
    c = Conv(env, 501, 12000, 30000)
    a1 = c.prompt()
    r1 = env.run(a1, 32)
    print(f"D A1 {stat_line(r1)} wall={r1['wall']:.1f}s", flush=True)
    eng.set_cache_ckpt(16384)
    big = env.sys_turn(env.corpus.stream(511, 3000)) + env.user_turn(env.corpus.stream(512, 99000)) + env.GEN
    base_ck = eng.cache_stats()["checkpoints"]
    s = env.run(big, 8, wait=False)
    t0 = time.time()
    while time.time() - t0 < 200 and eng.cache_stats()["checkpoints"] < base_ck + 2:
        time.sleep(0.25)
    ck = eng.cache_stats()["checkpoints"] - base_ck
    time.sleep(0.5)
    tc = time.time()
    s.cancel()
    r = env.wait(s)
    dt = time.time() - tc
    check("D cancel during a long prefill finishes `cancelled` within 3 s", r["fin"] == "cancelled" and dt < 3.0, f"{r['fin']} after {dt:.2f}s, {ck} checkpoints taken, {time.time() - t0:.0f}s into the prefill")
    st = eng.cache_stats()
    check("D after the cancel: the cache's byte counters equal the tracked device allocations", dev_bytes(st) == eng.tracked_cache_bytes() and st["bytes"] <= st["budget"],
          f"bytes={st['bytes']} host={st.get('entry_host_bytes')} tracked={eng.tracked_cache_bytes()} entries={st['entries']} {[e['rows'] for e in st['list']]}")
    c.advance(r1["toks"], 1100)
    a2 = c.prompt()
    equal_cold(env, f"D conversation A's next turn after the cancelled prefill hits and == cold (P={len(a2)})", a2, 48, expect_boundary(len(a1)))
    eng.set_cache_ckpt(16384)
    rr = env.run(big, 8, digest=True)
    rcold = env.run(big, 8, digest=True, use_cache=False)
    check("D the retry restores a checkpoint of the cancelled prefill and == cold", rr["cached"] >= 16384 and rr["toks"] == rcold["toks"] and rr["digest"] == rcold["digest"],
          f"{stat_line(rr)} | cold ttft={rcold['ttft']:.0f}ms")
    eng.set_cache_ckpt(32768)
    # a cancel before the first chunk and a cancel while queued
    s1 = env.run(a2, 200, wait=False)
    s2 = env.run(a2, 8, wait=False)
    s2.cancel()
    r2 = env.wait(s2)
    s1.cancel()
    env.wait(s1)
    check("D a request cancelled while queued finishes `cancelled`", r2["fin"] == "cancelled", r2["fin"])
    st = eng.cache_stats()
    check("D counters still consistent", dev_bytes(st) == eng.tracked_cache_bytes() and eng.depth() == 0, f"bytes={st['bytes']} tracked={eng.tracked_cache_bytes()}")


# ------------------------------------------------------------------------------------------------------------------------------ E
def sec_E(env, n_req=300, budget_gib=3.0):
    eng, cp = env.eng, env.corpus
    eng.cache_clear()
    eng.set_cache_budget(budget_gib)
    eng.set_cache_verify(True)
    rng = random.Random(7)
    convs = [Conv(env, 601, 6000, 14000), Conv(env, 602, 8000, 9000), Conv(env, 603, 4000, 3000)]
    lastp = [None, None, None]
    budget = int(budget_gib * GIB)
    mem_min = [mem_available()]
    over = []
    stop_ev = threading.Event()

    def sampler():
        while not stop_ev.is_set():
            mem_min[0] = min(mem_min[0], mem_available())
            time.sleep(1.0)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    maxb, errors, cancelled = 0, 0, 0
    greedy_hits = []  # (ids, n, toks, cached)
    counts = {"main": 0, "main_hit": 0, "side": 0, "cancel": 0, "sampled": 0, "logprobs": 0}
    t0 = time.time()
    for i in range(n_req):
        x = rng.random()
        if x < 0.30:  # a main turn
            k = rng.randrange(len(convs))
            c = convs[k]
            p = c.prompt()
            if len(p) > 36000:  # restart the conversation
                convs[k] = c = Conv(env, 650 + i, rng.randrange(3000, 9000), rng.randrange(2000, 9000))
                lastp[k] = None
                p = c.prompt()
            r = env.run(p, 48)
            counts["main"] += 1
            if lastp[k]:
                exp = expect_boundary(lastp[k])
                counts["main_hit"] += int(r["cached"] >= exp)
            lastp[k] = len(p)
            if r["cached"] > 0 and len(greedy_hits) < 30:
                greedy_hits.append((p, 48, r["toks"], r["cached"]))
            c.advance(r["toks"], rng.randrange(600, 1800))
        elif x < 0.72:  # a side request
            P = rng.choice([700, 1200, 1800, 2600, 4000, 9000])
            ids = env.sys_turn(cp.stream(700 + rng.randrange(6), 500 + rng.randrange(3) * 400)) + env.user_turn(cp.stream(2000 + i, P)) + env.GEN
            r = env.run(ids, rng.choice([8, 16, 32]))
            counts["side"] += 1
        elif x < 0.80:  # a cancel: during the prefill of a mid-size fresh prompt or after a few tokens
            ids = env.sys_turn(cp.stream(800 + i, 2000)) + env.user_turn(cp.stream(3000 + i, rng.randrange(6000, 20000))) + env.GEN
            s = env.run(ids, 200, wait=False)
            time.sleep(rng.choice([0.05, 0.4, 1.5, 4.0]))
            s.cancel()
            r = env.wait(s)
            counts["cancel"] += 1
            cancelled += int(r["fin"] == "cancelled")
        elif x < 0.93:  # sampled
            c = convs[rng.randrange(len(convs))]
            r = env.run(c.prompt(), 40, temperature=0.8, top_k=20, top_p=0.95, seed=rng.randrange(1 << 30))
            counts["sampled"] += 1
        elif x < 0.97:
            ids = env.sys_turn(cp.stream(900, 500)) + env.user_turn(cp.stream(4000 + i, 800)) + env.GEN
            r = env.run(ids, 6, logprobs=2)
            counts["logprobs"] += 1
        else:  # a repeat of a conversation's current prompt (a full-prefix hit, or a re-prefill of the tail)
            c = convs[rng.randrange(len(convs))]
            r = env.run(c.prompt(), 8)
        if r["fin"] == "error" or r["err"]:
            errors += 1
            print(f"E request {i} error: {r['err']}", flush=True)
        st = eng.cache_stats()
        maxb = max(maxb, st["bytes"])
        tr = eng.tracked_cache_bytes()
        if st["bytes"] > budget or tr != dev_bytes(st):
            over.append((i, st["bytes"], tr))
        if i % 25 == 24:
            print(f"E {i + 1} requests, {time.time() - t0:.0f}s: entries {st['entries']} bytes {st['bytes'] / 2**20:.0f} MB (max {maxb / 2**20:.0f}) budget {budget / 2**20:.0f} MB "
                  f"hits {st['hits']} misses {st['misses']} evictions {st['evictions']} protect_drops {st['protect_drops']} verify {st['verify_ok']}/{st['verify_fail']} "
                  f"memavail min {mem_min[0] / GIB:.1f} GiB", flush=True)
    stop_ev.set()
    th.join()
    st = eng.cache_stats()
    check(f"E soak {n_req} requests: no errors", errors == 0, f"{errors} errors, counts {counts}, {time.time() - t0:.0f}s")
    check(f"E memory within budget at every request and tracked allocations == cache counters", not over and maxb <= budget,
          f"max cache bytes {maxb / 2**20:.0f} MB <= budget {budget / 2**20:.0f} MB; violations {over[:3]}; end bytes {st['bytes']} tracked {eng.tracked_cache_bytes()}; "
          f"MemAvailable min {mem_min[0] / GIB:.2f} GiB (floor 4 GiB reserve)")
    check("E the 4 GiB reserve held (MemAvailable never below it)", mem_min[0] >= 4 * GIB, f"min {mem_min[0] / GIB:.2f} GiB")
    check("E verify hashes: every restore matched", st["verify_fail"] == 0 and st["verify_ok"] > 0, f"ok {st['verify_ok']} fail {st['verify_fail']}")
    check("E cancels finished `cancelled`", cancelled == counts["cancel"], f"{cancelled} / {counts['cancel']}")
    main_rate = counts["main_hit"] / max(1, counts["main"] - 3)
    print(f"E main turns that hit their previous snapshot: {counts['main_hit']} / {counts['main']} (3 first turns)", flush=True)
    RES["info"]["E"] = {"counts": counts, "main_hit_rate": main_rate, "stats": {k: v for k, v in st.items() if k != "list"}, "max_bytes": maxb, "budget": budget,
                        "mem_min_gib": mem_min[0] / GIB}
    eng.set_cache_verify(False)
    # pass 2: the snapshot-sourced greedy outputs again, cold, after clearing the cache
    eng.cache_clear()
    bad = 0
    for p, n, toks, cached in greedy_hits:
        rc = env.run(p, n, use_cache=False)
        bad += int(rc["toks"] != toks)
    check(f"E {len(greedy_hits)} snapshot-sourced greedy outputs == cold", bad == 0, f"{bad} mismatches")
    eng.set_cache_budget(float(args.budget_gib))


# ------------------------------------------------------------------------------------------------------------------------------ F
def sec_F(env, lens=(32768, 100000)):
    eng = env.eng
    eng.set_cache_verify(False)
    rows = []
    for L in lens:
        eng.cache_clear()
        sys_len = 12000
        c = Conv(env, 701 + L // 1024, sys_len, L - sys_len - 80)
        p1 = c.prompt()
        t0 = time.time()
        r1 = env.run(p1, 48)
        cold1 = r1["ttft"]
        print(f"F{L} turn 1 (cold) {stat_line(r1)} wall={time.time() - t0:.1f}s", flush=True)
        outs = r1["toks"]
        for tl in (1100, 150, 2500):
            cc = copy.copy(c)
            cc.advance(outs, tl)
            fp = cc.prompt()
            rc = env.run(fp, 48)
            new_rows = len(fp) - rc["cached"]
            rows.append({"history": L, "P": len(fp), "cached": rc["cached"], "new_rows": new_rows, "ttft_ms": rc["ttft"], "prefill_ms": rc["st"]["prefill_ms"], "restore_ms": rc["st"]["restore_ms"],
                         "restore_mb": rc["st"]["restore_bytes"] / 2**20, "tool_tokens": tl})
            print(f"F{L} follow-up +{tl} tokens: {stat_line(rc)} new_rows={new_rows}", flush=True)
        cc = copy.copy(c)
        cc.advance(outs, 1100)
        fp = cc.prompt()
        rcold = env.run(fp, 48, use_cache=False)
        rows.append({"history": L, "P": len(fp), "cold": True, "ttft_ms": rcold["ttft"], "prefill_ms": rcold["st"]["prefill_ms"]})
        print(f"F{L} cold follow-up: {stat_line(rcold)}", flush=True)
    RES["info"]["F"] = rows


def main():
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default="A,B,C,D,E,F")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--max-seq", type=int, default=131072)
    ap.add_argument("--lens", default="8192,32768,65536,130000")
    ap.add_argument("--budget-gib", type=float, default=-1.0, help="< 0: the automatic budget")
    ap.add_argument("--soak", type=int, default=300)
    args = ap.parse_args()
    tok = make_tok(args.model)
    corpus = Corpus(tok)
    t0 = time.time()
    eng = q.ServeEngine.load(args.model, {"max_seq": args.max_seq})
    print(f"engine loaded in {time.time() - t0:.0f}s; mem {eng.mem_info()}", flush=True)
    eng.set_cache_budget(1.0)
    warm = np.asarray(corpus.stream(1, 600), np.int32)
    s = eng.start(warm, 16, STOP)  # warm-up (graphs, kernels)
    while s.poll(200)[1] != 2:
        pass
    eng.cache_clear()
    auto = eng.auto_cache_budget()
    args.budget_gib = auto if args.budget_gib < 0 else args.budget_gib
    eng.set_cache_budget(args.budget_gib)
    eng.set_cache_verify(True)
    mi = eng.mem_info()
    print(f"budget {args.budget_gib:.2f} GiB (auto {auto:.2f}); MemAvailable {mi['mem_available'] / GIB:.2f} GiB, device free {mi['free'] / GIB:.2f} GiB", flush=True)
    RES["info"]["budget_gib"] = args.budget_gib
    RES["info"]["auto_budget_gib"] = auto
    RES["info"]["mem_available_gib"] = mi["mem_available"] / GIB
    RES["info"]["page_bytes"] = eng.cache_stats()["page_bytes"]
    RES["info"]["snap_bytes"] = eng.cache_stats()["snap_bytes"]
    env = Env(eng, tok, corpus)
    secs = args.sections.split(",")
    for name in secs:
        t = time.time()
        print(f"==== section {name}", flush=True)
        if name == "A":
            sec_A(env, [int(x) for x in args.lens.split(",")])
        elif name == "B":
            sec_B(env)
        elif name == "C":
            sec_C(env)
        elif name == "D":
            sec_D(env)
        elif name == "E":
            sec_E(env, args.soak)
        elif name == "F":
            sec_F(env)
        print(f"==== section {name} took {time.time() - t:.0f}s; cache {({k: v for k, v in eng.cache_stats().items() if k != 'list'})}", flush=True)
        json.dump(RES, open(args.out, "w"), indent=1)
    RES["fails"] = FAILS
    json.dump(RES, open(args.out, "w"), indent=1)
    print("FAILS:", FAILS, flush=True)
    eng.shutdown()
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
