#!/usr/bin/env python3
"""Q3 speed measurements of the fast T=1 decode: (a) tokens/s at 128 / 8192 / 32768 context, (b) per-kernel cold-L2 bandwidth.
(a) The context is synthetic (random k / v / indexer keys in the KV caches of the 10 attention layers, zero GDN state): decode time does not
depend on the cache contents except through the selection (dense below 2052 visible tokens, sparse top-512 above), which random keys exercise
as real ones do. 64 timed steps after 4 warm-up steps; per-step events (graph launches back to back, device token feedback); median.
B = 238.4 GB/s. usage: q4m_fast_bench.py --model DIR --out FILE [--ctx 128,8192,32768] [--kv-fp8] [--kernels]"""
import argparse
import json
import sys
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
B_GBS = 238.4

KERNELS = [("gdn_gemv", "GDN qkv+z+b+a GEMV (MXFP8 K 2048 + BF16)", True), ("gdn_out", "GDN out_proj (gated-norm prologue, MXFP8 K 4096)", True),
           ("qsa_gemv", "QSA q/k/v + idx GEMV", True), ("qsa_o", "QSA o_proj (MXFP8 K 4096)", True), ("router", "router + shared gate GEMV", False),
           ("ple_kv", "PLE key+value GEMV (BF16)", True), ("lm_head", "lm_head GEMV (BF16, argmax epilogue)", True),
           ("hc_down", "HC down+inject", True), ("hc_up", "HC up+mix", True), ("hc_pair", "HC mix (2 launches)", True),
           ("moe_gate_up", "MoE gate/up (8 NVFP4 + BF16 shared)", True), ("moe_down", "MoE down + combine", True),
           ("moe_pair", "MoE pair (2 launches)", True), ("gdn_step", "GDN recurrence (state r+w)", True), ("moe_topk", "router top-k", False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", default="128,8192,32768")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--kernels", action="store_true")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--variants", default="graph,graph_pdl,eager")
    ap.add_argument("--attn-pos", default="128,2051,8192,32768")
    a = ap.parse_args()
    import _dgxi_q4m as q
    ctxs = [int(x) for x in a.ctx.split(",") if x]
    max_seq = max(ctxs + [int(x) for x in a.attn_pos.split(",") if x]) + 4400
    eng = q.Engine(a.model, max_seq=max_seq, kv_fp8=a.kv_fp8, arena_mib=1024, mtp=False)
    res = dict(B_gbs=B_GBS, kv_fp8=a.kv_fp8, max_seq=max_seq, decode={}, kernels={})
    for c in ctxs:
        res["decode"][str(c)] = {}
        for v in a.variants.split(","):
            graph = v.startswith("graph")
            pdl = v.endswith("pdl")
            eng.reset()
            eng.fast_synth(c, 1)
            eng.set_pdl(pdl)
            eng.fast_begin(pdl)
            eng.fast_time(4, graph)  # warm-up (also captures the graph)
            ms = eng.fast_time(a.steps, graph)
            med = float(np.median(ms))
            res["decode"][str(c)][v] = dict(median_ms=med, p90_ms=float(np.percentile(ms, 90)), min_ms=float(np.min(ms)), tok_s=1000.0 / med)
            print(f"ctx {c} {v}: median {med:.3f} ms  {1000.0 / med:.2f} tok/s  (min {np.min(ms):.3f}, p90 {np.percentile(ms, 90):.3f})", flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
    if a.kernels:
        eng.reset()
        eng.fast_synth(128, 1)
        eng.set_pdl(False)
        eng.fast_begin(False)
        for name, desc, gated in KERNELS:
            r = eng.fast_kbench(name, 40, 0)
            r["pct_B"] = 100.0 * r["gbs"] / B_GBS
            r["desc"] = desc
            res["kernels"][name] = r
            print(f"{name:12s} {r['us']:9.1f} us  {r['bytes'] / 1e6:8.2f} MB  {r['gbs']:7.1f} GB/s  {r['pct_B']:5.1f} % of B   {desc}", flush=True)
        for pos in [int(x) for x in a.attn_pos.split(",") if x]:
            eng.reset()
            eng.fast_synth(pos, 3)
            for name in ("select", "attn"):
                r = eng.fast_kbench(name, 40, pos)
                r["pct_B"] = 100.0 * r["gbs"] / B_GBS
                res["kernels"][f"{name}@{pos}"] = r
                print(f"{name}@{pos:<6d} {r['us']:9.1f} us  {r['bytes'] / 1e6:8.2f} MB  {r['gbs']:7.1f} GB/s  (count {r.get('count', 0):.0f})", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
