#!/usr/bin/env python3
"""LX (1M context) engine-level gates on the real model, one engine load per process (run inside run_lx.sh: GPU lock, 60 GiB floor, watchdog).
Sections (--do, comma list), for each --lens entry (128k, 256k, 512k, 1m = the prompts of tools/ref_dump_q4m/make_needles_lx.py):
  mem       tracked device bytes, cudaMemGetInfo, MemAvailable after the load (and the minimum MemAvailable seen during the run)
  identity  the bitwise invariants on the d50 needle prompt: Engine.prefill chunk 8192 vs 4096 (vs 1024 below 512K): last-row mixer output, the 30
            GDN states and 4 decode-step logits bit-identical; T = 1 fast_generate (48 tokens) == spec_generate (K = 3 and auto, chunk 1024, the
            server's chunk) tokens; cold prefill time and tok/s (chunk 8192), T = 1 decode tok/s
  needles   the 5 depth prompts x 2 needles, thinking off, greedy, spec_generate (auto-K, stop 248046 / 248044, max_new 64): both values exact
  speed     spec_generate on the d50 prompt with no stop id, 256 new tokens, chunk 1024 (the server's): TTFT (ms_begin), decode tok/s, ms / cycle
  base      the same with the T = 1 fast decode
Output: one JSON per run (--out), appended per section."""
import argparse
import json
import os
import re
import sys
import threading
import time
import hashlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
STOP = [248046, 248044]
LEN = {"128k": 131008, "256k": 262080, "512k": 524224, "1m": 1048000}


def mem_avail():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable"):
            return int(ln.split()[1]) * 1024
    return 0


class MinMem(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.min = mem_avail()
        self.stop_ = False

    def run(self):
        while not self.stop_:
            self.min = min(self.min, mem_avail())
            time.sleep(0.25)


def load(d, name):
    return json.load(open(os.path.join(d, name, "tokens.json")))


def md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def sig(q, eng, ids, chunk, n_dec=48):
    """Bitwise signature of a cold prefill at `chunk`: last mixer row, GDN conv / state of the 30 linear layers, logits of 4 decode steps, and
    n_dec fast-decode tokens (timed)."""
    eng.reset()
    eng.mtp_reset()
    t0 = time.perf_counter()
    h, _ = eng.prefill(ids, 0, chunk, 1)
    dt = time.perf_counter() - t0
    tok0 = int(eng.argmax_logits(h[-1:])[0])
    gd = hashlib.md5()
    for L in range(40):
        try:
            c, S = eng.gdn_state(L)
        except Exception:
            continue
        gd.update(np.ascontiguousarray(c).tobytes())
        gd.update(np.ascontiguousarray(S).tobytes())
    eng.set_pdl(True)
    eng.fast_begin(True)
    lg, pre = [], []
    t = tok0
    for _ in range(4):
        nx, l = eng.fast_step(t, False, True)
        lg.append(md5(l))
        pre.append(int(nx))
        t = int(nx)
    ts = time.perf_counter()
    out = pre + [int(x) for x in eng.fast_generate(t, n_dec - 4, True)]
    dd = time.perf_counter() - ts
    return dict(chunk=chunk, prefill_s=dt, prefill_tok_s=len(ids) / dt, h=md5(h), gdn=gd.hexdigest(), logits4=lg, tok0=tok0, toks=out,
                t1_tok_s=(len(out) - 4) / dd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--needles", default="/src/goldens/q4m/needles")
    ap.add_argument("--max-seq", type=int, default=1048640)
    ap.add_argument("--lens", default="128k,256k")
    ap.add_argument("--do", default="mem,identity,needles,speed")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--arena-mib", type=int, default=1024)
    ap.add_argument("--chunks", default="4096,1024")
    ap.add_argument("--speed-only", default="", help="lens that only get the speed section")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _dgxi_q4m as q
    from server.model_select import make_tok
    tok = make_tok(a.model)
    mm = MinMem()
    mm.start()
    res = dict(max_seq=a.max_seq, kv_fp8=a.kv_fp8, mem_avail_before_GiB=mem_avail() / 2**30)
    t0 = time.time()
    eng = q.Engine(a.model, max_seq=a.max_seq, kv_fp8=a.kv_fp8, arena_mib=a.arena_mib)
    res["load_s"] = time.time() - t0
    res["mem_after_load"] = dict(mem_avail_GiB=mem_avail() / 2**30, tracked=q.lx_tracked())
    print("loaded", json.dumps({k: v for k, v in res.items()}, default=str), flush=True)
    do = a.do.split(",")

    def save():
        res["min_mem_avail_GiB"] = mm.min / 2**30
        json.dump(res, open(a.out, "w"), indent=1, default=str)

    # warm-up: kernels, graphs, allocations (also grows the prefill slab to its final size)
    first = load(a.needles, f"n{a.lens.split(',')[0]}_d50")["input_ids"]
    eng.spec_generate(np.array(first[:9000], np.int64), -1, 0.0, True, True, 16, STOP, 1024)
    eng.reset()
    eng.prefill(np.array(first[:8192], np.int64), 0, 8192, 1)
    res["mem_after_warm"] = dict(mem_avail_GiB=mem_avail() / 2**30, tracked=q.lx_tracked())
    save()
    for L in a.lens.split(","):
        r = res.setdefault(L, {})
        d50 = load(a.needles, f"n{L}_d50")
        ids = np.array(d50["input_ids"], np.int64)
        do_l = ["speed"] if L in a.speed_only.split(",") else do
        if "identity" in do_l:
            ch = [8192] + [int(x) for x in a.chunks.split(",") if int(x) > 0 and not (L in ("512k", "1m") and int(x) < 4096)]
            sigs = []
            for c in ch:
                s = sig(q, eng, ids, c)
                sigs.append(s)
                print(L, "sig chunk", c, "prefill", round(s["prefill_s"], 1), "s", round(s["prefill_tok_s"]), "tok/s; T=1", round(s["t1_tok_s"], 1), "tok/s", flush=True)
            base = sigs[0]
            r["chunk_invariance"] = [dict(chunk=s["chunk"], h=s["h"] == base["h"], gdn=s["gdn"] == base["gdn"], logits4=s["logits4"] == base["logits4"],
                                          toks=s["toks"] == base["toks"]) for s in sigs[1:]]
            r["prefill"] = [dict(chunk=s["chunk"], secs=s["prefill_s"], tok_s=s["prefill_tok_s"]) for s in sigs]
            r["t1_tok_s"] = base["t1_tok_s"]
            tf = [base["tok0"]] + base["toks"]
            sp = {}
            for k in ((-1,) if L == "1m" else (3, -1)):
                ts = time.perf_counter()
                out = [int(x) for x in eng.spec_generate(ids, k, 0.0, True, True, len(tf), [], 1024)]
                dt = time.perf_counter() - ts
                st = eng.spec_stats()
                sp[str(k)] = dict(equal=out[:len(tf)] == tf, n=len(out), wall_s=dt, ms_begin=st["ms_begin"], cycles=st["cycles"])
                print(L, "spec K", k, "== fast:", sp[str(k)]["equal"], flush=True)
            r["spec_eq_fast"] = sp
            r["identity_prompt"] = f"n{L}_d50"
            save()
        if "needles" in do_l:
            rows = []
            for dp in (5, 25, 50, 75, 95):
                nm = f"n{L}_d{dp:02d}"
                t = load(a.needles, nm)
                pid = np.array(t["input_ids"], np.int64)
                ts = time.perf_counter()
                out = [int(x) for x in eng.spec_generate(pid, -1, 0.0, True, True, 64, STOP, 8192)]
                dt = time.perf_counter() - ts
                st = eng.spec_stats()
                text = tok.decode(out)
                ok = [bool(re.search(rf"{nd['word']}\s*=\s*{nd['value']}\b", text)) for nd in t["needles"]]
                rows.append(dict(name=nm, depth=dp, P=len(pid), ok=ok, text=text, wall_s=dt, ms_begin=st["ms_begin"], completion=len(out)))
                print(nm, ok, repr(text[:80]), round(dt, 1), "s", flush=True)
                r["needles"] = rows
                r["needles_ok"] = sum(sum(x["ok"]) for x in rows)
                save()
        if "speed" in do_l:
            ts = time.perf_counter()
            out = [int(x) for x in eng.spec_generate(ids, -1, 0.0, True, True, min(256, a.max_seq - len(ids) - 16), [], 1024)]
            dt = time.perf_counter() - ts
            st = eng.spec_stats()
            toks = len(out) - 1
            r["speed_spec"] = dict(P=len(ids), ttft_ms=st["ms_begin"], decode_tok_s=toks / st["ms_cycles"] * 1000, cycles=st["cycles"],
                                   ms_per_cycle=st["ms_cycles"] / max(st["cycles"], 1), tok_per_cycle=st["tok_per_cycle"], alpha1=st["alpha1"], wall_s=dt)
            print(L, "speed", json.dumps(r["speed_spec"]), flush=True)
            save()
    save()
    mm.stop_ = True
    print("done; min MemAvailable %.1f GiB" % (mm.min / 2**30), flush=True)


if __name__ == "__main__":
    main()
