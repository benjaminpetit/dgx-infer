#!/usr/bin/env python3
"""Profiling driver for the DFlash2 speculative cycle of the q4m engine (docs/qwen4_profile2.md). Only calls existing engine entry points.
cuProfilerStart / Stop + NVTX range per cycle (nsys --capture-range=cudaProfilerApi / ncu --profile-from-start off).
usage (container, cwd /src): python3 tools/q4m_cuda/q4m_prof_df.py --prompts strata128 --k 3 --graph 1 --cycles 12 --out F.json"""
import argparse, ctypes, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(ROOT, "tools", "bench")):
    sys.path.insert(0, p)
try:
    _cu = ctypes.CDLL("libcuda.so.1")
except OSError:
    _cu = None
try:
    import torch
    _nv = torch.cuda.nvtx
except Exception:
    _nv = None
def p_start():
    if _cu: _cu.cuProfilerStart()
def p_stop():
    if _cu: _cu.cuProfilerStop()
def push(n):
    if _nv: _nv.range_push(n)
def pop():
    if _nv: _nv.range_pop()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model"); ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--dv-order", default="/src/server/draft_order_q4m.bin")
    ap.add_argument("--prompts", default="strata128"); ap.add_argument("--k", default="3")
    ap.add_argument("--graph", type=int, default=1); ap.add_argument("--pdl", type=int, default=1)
    ap.add_argument("--cycles", type=int, default=12); ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--dv", type=int, default=65536); ap.add_argument("--max-seq", type=int, default=34816)
    ap.add_argument("--drafter", default="dflash"); ap.add_argument("--long", default="/goldens/q4m/long")
    ap.add_argument("--arena-mib", type=int, default=6144)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _dgxi_q4m as q
    import q4m_spec_bench as sb
    names = a.prompts.split(",")
    prompts = {}
    std = [n for n in names if not n.startswith("long")]
    if std:
        prompts.update(sb.build_prompts(a.model, std))
    for n in names:
        if n.startswith("long"):   # long32k -> goldens l32k tokens
            sz = n[4:]
            prompts[n] = ([int(x) for x in json.load(open(os.path.join(a.long, "l" + sz, "tokens.json")))["input_ids"]], "gold")
    eng = q.Engine(a.model, max_seq=a.max_seq, kv_fp8=False, arena_mib=a.arena_mib)
    print("draft order:", eng.set_draft_order(a.dv_order), flush=True)
    if a.drafter == "dflash":
        eng.df_load(a.ckpt); print("drafter:", eng.df_info(), flush=True)
        q.set_dflash_default(True)
    else:
        eng.set_mtp_prefill_fast(True); q.set_dflash_default(False)
    graph = bool(a.graph); pdl = bool(a.pdl)
    res = {}
    for nm in names:
        ids = np.array(prompts[nm][0], dtype=np.int64)
        for K in [int(x) for x in a.k.split(",")]:
            tag = f"df_{nm}_K{K}_{'graph' if graph else 'eager'}_{'pdl' if pdl else 'nopdl'}"
            eng.spec_begin(ids, K, 0.0, graph, pdl, 600, [], 1024, draft_vocab=a.dv)
            for _ in range(a.warm):
                eng.spec_cycle()
            walls, ncommit = [], []
            p_start(); push(tag)
            for i in range(a.cycles):
                push(f"cycle{i}")
                t0 = time.perf_counter()
                out = eng.spec_cycle()
                walls.append((time.perf_counter() - t0) * 1000)
                ncommit.append(len(out))
                pop()
                if eng.spec_done(): break
            pop(); p_stop()
            st = eng.spec_stats()
            row = dict(P=len(ids), K=K, graph=graph, pdl=pdl, cycles=len(walls), wall_ms_median=float(np.median(walls)), wall_ms_all=[round(w, 2) for w in walls],
                       committed_per_cycle=ncommit, stats={k: (float(v) if not isinstance(v, (list, dict)) else v) for k, v in st.items()})
            res[tag] = row
            print(tag, {k: v for k, v in row.items() if k not in ("wall_ms_all",)}, flush=True)
            eng.spec_end()
    json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
