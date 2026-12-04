#!/usr/bin/env python3
"""Q4 check of the fast prefill kernels against the Q2 reference path on the SAME engine (so both read identical weights and state layouts).
For a golden prompt: Q2 forward (taps on) gives every layer's input state; then per layer, from that input, the Q2 `layer` and the fast
`layer_fast` run (state reset in between) and every shared tap is compared (rel-rms, cosine, max |d|, and for router ids the set equality).
usage: q4m_pf_check.py --model DIR --golden goldens/q4m/cutlass_a --prompt p2 [--layers all|0,3] [--kv-fp8] --out FILE"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from q4m_cuda import CudaModel, to_u16, BF  # noqa: E402


def f32(t):
    return t.float().cpu().numpy() if hasattr(t, "float") else np.asarray(t, dtype=np.float32)


def rr(a, b):
    a, b = f32(a).ravel(), f32(b).ravel()
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--golden", default="goldens/q4m/cutlass_a")
    ap.add_argument("--prompt", default="p2")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--ids-n", type=int, default=0, help="synthetic prompt of this many tokens (random ids) instead of the golden prompt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.ids_n:
        rng = np.random.default_rng(1)
        ids = rng.integers(1000, 200000, size=a.ids_n).tolist()
    else:
        ids = json.load(open(os.path.join(a.golden, a.prompt, "tokens.json")))["input_ids"]
    ids_t = torch.tensor(ids, dtype=torch.int64)
    T = len(ids)
    m = CudaModel(a.model, kv_fp8=a.kv_fp8, max_seq=a.max_seq, fast=True, mtp=False)
    eng = m.eng
    layers = list(range(m.L)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    eng.reset()
    eng.set_tap(True)
    eng.forward(ids_t.numpy(), -1)
    taps = eng.take_taps()
    eng.set_tap(False)
    res = []
    idn = ids_t.numpy()
    for L in layers:
        key = "ple.in" if L == 1 else f"L{L:02d}.attn_hc.state_in"
        X = taps[key]
        eng.reset()
        eng.set_tap(True)
        ref = eng.layer(L, X, idn, 0)
        tr = eng.take_taps()
        gs_ref = eng.gdn_state(L) if not m.is_attn[L] else None
        eng.reset()
        eng.set_tap(True)
        fast = eng.layer_fast(L, X, idn, 0)
        tf = eng.take_taps()
        gs_fast = eng.gdn_state(L) if not m.is_attn[L] else None
        eng.set_tap(False)
        row = dict(L=L, post_state=rr(fast.view(np.uint16).astype(np.uint32), ref.view(np.uint16).astype(np.uint32)) if False else None)
        def t2f(x):
            return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).view(BF).float().numpy() if x.dtype == np.uint16 else x
        row["post_state"] = rr(t2f(fast), t2f(ref))
        row["bit_equal_frac"] = float(np.mean(fast == ref))
        for k in sorted(tr):
            if k not in tf or tr[k].shape != tf[k].shape:
                continue
            name = k[4:]
            if name.endswith("router_topk_ids"):
                ok = np.mean([set(tr[k][i].tolist()) == set(tf[k][i].tolist()) for i in range(tr[k].shape[0])])
                row["router_set_eq"] = float(ok)
            elif tr[k].dtype in (np.uint16, np.float32):
                row[name] = rr(t2f(tf[k]), t2f(tr[k]))
        if gs_ref is not None:
            row["ssm_state"] = rr(gs_fast[1], gs_ref[1])
            row["conv_hist"] = rr(t2f(gs_fast[0]), t2f(gs_ref[0]))
        # MoE segment teacher-forced from the same block input: exact comparison of the router, routed and shared outputs
        bi = tr[f"L{L:02d}.mlp_hc.block_input"]
        eng.set_tap(True)
        r1, s1, g1 = eng.moe(L, bi)
        t1 = eng.take_taps()
        r2, s2, g2 = eng.moe_fast(L, bi)
        t2 = eng.take_taps()
        eng.set_tap(False)
        row["tf_moe_routed"] = rr(t2f(r2), t2f(r1))
        row["tf_moe_routed_bit_eq"] = float(np.mean(r1 == r2))
        row["tf_moe_shared"] = rr(t2f(s2), t2f(s1))
        row["tf_moe_shared_bit_eq"] = float(np.mean(s1 == s2))
        row["tf_moe_gate_logit"] = rr(t2f(g2), t2f(g1))
        i1, i2 = t1[f"L{L:02d}.router_topk_ids"], t2[f"L{L:02d}.router_topk_ids"]
        row["tf_router_set_eq"] = float(np.mean([set(i1[i].tolist()) == set(i2[i].tolist()) for i in range(i1.shape[0])]))
        res.append(row)
        keys = ["post_state", "attn_hc.block_input", "attn.out", "gdn.core_out_prenorm", "attn.o_proj_in", "ssm_state", "tf_moe_routed", "tf_moe_routed_bit_eq", "tf_moe_shared", "tf_router_set_eq"]
        print(f"L{L:02d} " + " ".join(f"{k}={row[k]:.2e}" for k in keys if k in row), flush=True)
    json.dump(dict(T=T, kv_fp8=a.kv_fp8, rows=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
