#!/usr/bin/env python3
"""Profiling driver for Nsight Systems / Nsight Compute runs of the qwen4_moe engine (docs/qwen4_profile.md). It only calls existing
engine entry points; the region to profile is bracketed with cuProfilerStart / cuProfilerStop (nsys --capture-range=cudaProfilerApi
--capture-range-end=repeat, ncu --profile-from-start off) and NVTX ranges, so the model load, warm-up and graph captures stay out of the reports.
modes:
  decode    --ctx 128,8192 --pdl 1,0 --graph 1 --steps 24     T = 1 decode (synthetic context as q4m_fast_bench); --graph 0 --steps 1 for ncu (eager)
  spec      --prompts strata128,strata8k --k 1,3 --graph 1 --cycles 12   speculative cycles (fixed K, tau 0): verify T = K + 1 + drafter + accept / commit
  prefill   --lens 8192,65536 --chunks 8192,1024                chunked prefill (prefixes of the frozen long prompt)
usage (inside the container, cwd /src): python3 tools/q4m_cuda/q4m_prof_driver.py MODE --out FILE.json [...]"""
import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))

try:
    _cu = ctypes.CDLL("libcuda.so.1")
except OSError:
    _cu = None
try:
    import torch  # only for NVTX
    _nv = torch.cuda.nvtx
except Exception:  # noqa: BLE001
    _nv = None


def p_start():
    if _cu:
        _cu.cuProfilerStart()


def p_stop():
    if _cu:
        _cu.cuProfilerStop()


def push(name):
    if _nv:
        _nv.range_push(name)


def pop():
    if _nv:
        _nv.range_pop()


def say(*a):
    print(*a, flush=True)


def run_decode(a):
    import _dgxi_q4m as q
    ctxs = [int(x) for x in a.ctx.split(",")]
    eng = q.Engine(a.model, max_seq=max(ctxs) + 4400, kv_fp8=False, arena_mib=1024, mtp=False)
    res = {}
    for c in ctxs:
        for graph, pdl in [(bool(int(g)), bool(int(x))) for g in str(a.graph).split(",") for x in a.pdl.split(",")]:
            eng.reset()
            eng.fast_synth(c, 1)
            eng.set_pdl(pdl)
            eng.fast_begin(pdl)
            eng.fast_time(4, graph)
            tag = f"decode_ctx{c}_pdl{int(pdl)}_{'graph' if graph else 'eager'}"
            p_start()
            push(tag)
            t0 = time.perf_counter()
            ms = eng.fast_time(a.steps, graph)
            wall = time.perf_counter() - t0
            pop()
            p_stop()
            res[tag] = dict(median_ms=float(np.median(ms)), min_ms=float(np.min(ms)), wall_ms_per_step=wall * 1000 / a.steps)
            say(tag, res[tag])
    json.dump(res, open(a.out, "w"), indent=1)


def run_spec(a):
    import _dgxi_q4m as q
    import q4m_spec_bench as sb
    names = a.prompts.split(",")
    prompts = sb.build_prompts(a.model, names)
    eng = q.Engine(a.model, max_seq=a.max_seq, kv_fp8=False, arena_mib=6144)
    eng.set_mtp_prefill_fast(True)
    graph = bool(int(a.graph))
    res = {}
    for nm in names:
        ids = np.array(prompts[nm][0], dtype=np.int64)
        for K in [int(x) for x in a.k.split(",")]:
            tag = f"spec_{nm}_K{K}_{'graph' if graph else 'eager'}"
            eng.spec_begin(ids, K, 0.0, graph, True, 512, [], 1024)
            for _ in range(a.warm):
                eng.spec_cycle()
            row = {}
            if a.stage_prof and not graph:
                pass
            if a.stage_prof:
                row["stage_prof_T"] = {}
                for T in sorted({K + 1}):
                    row["stage_prof_T"][str(T)] = {k: round(v, 3) for k, v in eng.spec_profile(T, 5, False).items()}
                row["chain"] = {k: round(v, 3) for k, v in eng.spec_profile(1, 5, True).items()}
            walls = []
            p_start()
            push(tag)
            for i in range(a.cycles):
                push(f"cycle{i}")
                t0 = time.perf_counter()
                out = eng.spec_cycle()
                walls.append((time.perf_counter() - t0) * 1000)
                pop()
                if eng.spec_done():
                    break
            pop()
            p_stop()
            st = eng.spec_stats()
            row.update(P=len(ids), K=K, graph=graph, cycles=len(walls), wall_ms_median=float(np.median(walls)), wall_ms_all=[round(w, 2) for w in walls],
                       stats={k: (float(v) if not isinstance(v, (list, dict)) else v) for k, v in st.items()})
            res[tag] = row
            say(tag, {k: v for k, v in row.items() if k != "wall_ms_all"})
            eng.spec_end()
    json.dump(res, open(a.out, "w"), indent=1)


def run_union(a):
    """verify passes of T rows whose tokens come from (A) the real greedy continuation of one sequence, (B) tokens of unrelated text (a proxy for rows of
    different sequences: no token correlation), (C) uniformly random vocabulary ids. The engine has one sequence state, so only the expert choice of the rows
    differs (that is what sets the size of the MoE union); every variant is a real verify pass (spec_test_verify, eager) on the same 128-token context."""
    import _dgxi_q4m as q
    import q4m_spec_bench as sb
    prompts = sb.build_prompts(a.model, ["strata128", "strata8k"])
    ids = prompts["strata128"][0]
    other = prompts["strata8k"][0]
    eng = q.Engine(a.model, max_seq=a.max_seq, kv_fp8=False, arena_mib=6144)
    eng.set_mtp_prefill_fast(True)
    rng = np.random.default_rng(5)
    t0 = sb.begin(eng, ids)
    eng.fast_begin(True)
    real = [t0] + [int(x) for x in eng.fast_generate(t0, 9, True)]
    res = {}
    for T in [int(x) for x in a.rows.split(",")]:
        var = {"A_real_consecutive": real[:T],
               "B_unrelated_text": [int(other[i]) for i in rng.choice(len(other) - 8, T, replace=False) + 4],
               "C_random_vocab": [int(x) for x in rng.integers(1000, 120000, size=T)]}
        for vn, toks in var.items():
            if vn[0] not in a.variants:
                continue
            t = sb.begin(eng, ids)
            eng.fast_begin(True)
            tag = f"union_T{T}_{vn}"
            for _ in range(a.warm_union):
                eng.spec_test_verify(toks, 0, False, False)
                t = sb.begin(eng, ids)
                eng.fast_begin(True)
            p_start()
            push(tag)
            r = eng.spec_test_verify(toks, 0, False, False)
            pop()
            p_stop()
            res[tag] = dict(toks=toks, committed=int(r[2]))
            say(tag, res[tag])
    json.dump(res, open(a.out, "w"), indent=1)


def run_prefill(a):
    import _dgxi_q4m as q
    src = np.array(json.load(open(os.path.join(a.long, a.src, "tokens.json")))["input_ids"], dtype=np.int64)
    lens = [int(x) for x in a.lens.split(",")]
    chunks = [int(x) for x in a.chunks.split(",")]
    eng = q.Engine(a.model, ple=True, mtp=False, max_seq=max(lens) + 640, kv_fp8=False, arena_mib=2048)
    eng.pf_configure(gdn_prec=1, moe_bm=0, sel_min_nb=513, profile=False)
    eng.reset()
    eng.prefill(src[:4096], 0, 8192, 1)  # warm-up
    for ch in sorted(set(chunks)):  # warm each chunk size (allocations / attributes)
        eng.reset()
        eng.prefill(src[:2 * ch if 2 * ch <= 4096 else 4096], 0, ch, 1)
    res = {}
    for n in lens:
        ids = np.ascontiguousarray(src[:n])
        for ch in chunks:
            tag = f"prefill_n{n}_chunk{ch}"
            eng.reset()
            p_start()
            push(tag)
            t0 = time.perf_counter()
            eng.prefill(ids, 0, ch, 1)
            wall = time.perf_counter() - t0
            pop()
            p_stop()
            res[tag] = dict(n=n, chunk=ch, secs=wall, tok_s=n / wall)
            say(tag, res[tag])
    json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["decode", "spec", "prefill", "union"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", default="128,8192")
    ap.add_argument("--pdl", default="1,0")
    ap.add_argument("--graph", default="1")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--prompts", default="strata128,strata8k")
    ap.add_argument("--k", default="1,3")
    ap.add_argument("--cycles", type=int, default=12)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--max-seq", type=int, default=9728)
    ap.add_argument("--stage-prof", type=int, default=0)
    ap.add_argument("--long", default="/goldens/q4m/long")
    ap.add_argument("--src", default="l128k")
    ap.add_argument("--rows", default="2,4,8")
    ap.add_argument("--variants", default="ABC")
    ap.add_argument("--warm-union", type=int, default=0)
    ap.add_argument("--lens", default="8192,65536")
    ap.add_argument("--chunks", default="8192,1024")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    {"decode": run_decode, "spec": run_spec, "prefill": run_prefill, "union": run_union}[a.mode](a)


if __name__ == "__main__":
    main()
