#!/usr/bin/env python3
"""Q2 gates for the CUDA reference engine (csrc/engine_q4m, module _dgxi_q4m) against the vLLM goldens (goldens/q4m/<run>).
Same checks and limits as the Q1 gates (tools/q4m_ref/q4m_gates.py: cos >= 0.999, rel-rms <= 1e-2, HC block_input / inj <= 2e-3, router sets 100 %,
PLE rows bit-exact; result names are identical so q4m_band.py reads the output unchanged), with the engine instead of the PyTorch reference.
  * p0, p1, p2, p5: teacher-forced per layer from the golden `attn_hc.state_in` (layer 1: `ple.in`).
  * p3, p4 (goldens keep only the last 64 rows): hybrid teacher forcing. Per layer the input is our own accumulated state for rows
    0..T-65 (the context) with the golden state for the last 64 rows; the layer output on the last 64 rows is compared. The MoE
    segment (token-wise) is exactly teacher-forced for all prompts from the golden `mlp_hc.block_input`.
usage: q4m_cuda_gates.py --model DIR --goldens goldens/q4m/cutlass_a --out FILE [--tf p0,p1,p2] [--hybrid p3,p4] [--layers all|3,9] [--kv-fp8]
       [--moe-mode 0|1] [--acc p0,..] [--greedy p0,p1]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))
from q4m_cuda import CudaModel, BF  # noqa: E402
import q4m_gates as G  # noqa: E402
from q4m_gates import Golden, cmp, rr, cosine, set_match, to_np  # noqa: E402

P_ = "model.language_model."
LIMITS = (("attn_hc.block_input", 2e-3), ("attn_hc.inj_logits", 2e-3), ("attn.out", 1e-2), ("mlp_hc.state_in", 1e-2),
          ("mlp_hc.block_input", 1e-2), ("moe.routed", 1e-2), ("moe.shared_raw", 1e-2), ("moe.out", 1e-2), ("gdn.core_out_prenorm", 1e-2),
          ("gdn.out_proj_in", 1e-2), ("attn.o_proj_in", 1e-2), ("post_state", 1e-2))


def teacher_forced(m, g, p, layers, res, ctx_states=None):
    """ctx_states: None (full golden rows) or {L: our accumulated state_in [T,8192] bf16 cuda} for the hybrid mode."""
    tk = g.tok(p)
    ids = torch.tensor(tk["input_ids"], dtype=torch.int64)
    T = len(ids)
    pos = torch.arange(T, device=m.dev)
    for L in layers:
        m.reset()
        m.taps = {}
        key = "c0/" + ("L01.ple.in" if L == 1 else f"L{L:02d}.attn_hc.state_in")
        X, e = g.get(p, key)
        Xt = torch.from_numpy(X).to(m.dev).to(BF)
        first = e["positions_kept"][0] if e.get("positions_kept") else 0
        if first > 0:  # hybrid: our context rows, golden rows for the kept tail
            Xf = ctx_states[L].clone()
            Xf[first:] = Xt
            Xt = Xf
        m.tap = True
        out = m.layer(L, Xt, ids.to(m.dev), pos)
        tp1 = dict(m.taps)
        m.tap = False
        gB, eB = g.get(p, f"c0/L{L:02d}.mlp_hc.block_input")
        gS = g.get(p, f"c0/L{L:02d}.mlp_hc.state_in")[0]
        gI = g.get(p, f"c0/L{L:02d}.mlp_hc.inj_logits")[0]
        Tm = gB.shape[0]
        m.taps = {}
        m.tap = True
        routed, shared, gl = m.moe(L, torch.from_numpy(gB).to(m.dev).to(BF))
        m.tap = False
        blk_out = routed.float() + torch.sigmoid(gl.float()) * shared.float()
        w2 = 2.0 * torch.sigmoid(torch.from_numpy(gI).to(m.dev).float() / m.S)
        Xs = torch.from_numpy(gS).to(m.dev).float().view(Tm, m.S, -1)
        post_tf = (Xs + blk_out.unsqueeze(1) * w2.unsqueeze(-1)).reshape(Tm, -1).to(BF)
        tp2 = dict(m.taps)
        tp2[f"L{L:02d}.post_state"] = post_tf
        tp2[f"L{L:02d}.moe.out"] = blk_out.to(BF)
        tp = dict(tp1)
        tp.update(tp2)  # moe.* / router / post_state / moe.out come from the exactly teacher-forced MoE segment
        tag = f"{p}.L{L:02d}"

        def gold(name):
            k = f"c0/L{L:02d}.{name}"
            return g.get(p, k)[0] if g.has(p, k) else None

        for name, lim in LIMITS:
            gv, tv = gold(name), tp.get(f"L{L:02d}.{name}")
            if name in ("post_state", "moe.out", "moe.routed", "moe.shared_raw"):
                pass
            if gv is None or tv is None:
                continue
            cmp(res, f"{tag}.{name}", to_np(tv), gv, lim)
        if not m.is_attn[L]:
            gi, go = gold("gdn.out_proj_in"), gold("attn.out")
            if gi is not None and go is not None:
                o = m.linear(f"{P_}layers.{L}.linear_attn.out_proj", torch.from_numpy(gi).to(m.dev).to(BF))
                cmp(res, f"{tag}.gdn.outproj_from_golden_in", to_np(o), go[-gi.shape[0]:], 1e-2)
        if L == 1:
            for ours, theirs in (("ple.out", "ple.out"), ("ple.kv_proj", "ple.kv_proj")):
                gv, tv = gold(theirs), tp1.get(ours)
                if gv is not None and tv is not None:
                    cmp(res, f"{tag}.{ours}", to_np(tv), gv, 1e-2)
            k = "c0/L01.ple.ngram_embedding"
            if g.has(p, k):
                _, e2 = g.get(p, k)
                raw = np.load(os.path.join(g.root, p, e2["file"]))
                lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(BF)
                dec = (lut[torch.from_numpy(raw.astype(np.int64))] * m.ple["scale"].cpu()).to(BF).float().numpy()
                cmp(res, f"{tag}.ple.rows_bit_exact", to_np(tp1["ple.ngram_embedding"]), dec, 0.0, 1.0)
        gid, gl_ = gold("router_topk_ids"), gold("router_logits")
        tid = tp.get(f"L{L:02d}.router_topk_ids")
        if gid is not None and tid is not None:
            frac = set_match(tid.cpu().numpy(), gid, gl_)
            exact = float(np.mean([set(tid.cpu().numpy()[r].tolist()) == set(gid[r].tolist()) for r in range(gid.shape[0])]))
            res.append(dict(name=f"{tag}.router_set_match", frac=frac, exact=exact, ok=frac >= 1.0))
            gw = gold("router_topk_weights")
            tw, tidn = tp[f"L{L:02d}.router_topk_weights"].cpu().numpy(), tid.cpu().numpy()
            sw = np.zeros_like(gw)
            for r in range(tw.shape[0]):
                d = {int(i): w for i, w in zip(tidn[r], tw[r])}
                sw[r] = [d.get(int(i), 0.0) for i in gid[r]]
            res.append(dict(name=f"{tag}.router_weights_rr", rr=rr(sw, gw), ok=rr(sw, gw) <= 1e-3))
        if first == 0 and not m.is_attn[L] and L in m.gdn_state:
            cs, ss = m.gdn_state[L]
            gv = gold("gdn.ssm_state_after")
            if gv is not None:
                cmp(res, f"{tag}.gdn.ssm_state_after", to_np(ss.transpose(1, 2)), gv, 1e-2)
        torch.cuda.empty_cache()


def accumulated(m, g, p, res, extra, keep=None):
    tk = g.tok(p)
    ids = torch.tensor(tk["input_ids"], dtype=torch.int64)
    m.reset()
    m.taps = {}
    m.tap = True
    t0 = time.time()
    blk, lg = m.forward(ids)
    m.tap = False
    extra[f"{p}.prefill_s"] = round(time.time() - t0, 1)
    for L in range(m.L):
        k = f"c0/L{L:02d}.post_state"
        if not g.has(p, k):
            continue
        gv, e = g.get(p, k)
        cmp(res, f"{p}.acc.L{L:02d}.post_state", to_np(m.taps[f"L{L:02d}.post_state"])[e["positions_kept"][0]:], gv, 1.0, 0.99)
    gv, e = g.get(p, "c0/final.mixer_out")
    cmp(res, f"{p}.acc.final.mixer_out", to_np(blk)[e["positions_kept"][0]:], gv, 1.0, 0.99)
    gl, _ = g.get(p, "c0/logits")
    ours = to_np(lg)
    res.append(dict(name=f"{p}.acc.logits_argmax", ok=bool(int(np.argmax(ours)) == int(np.argmax(gl))), rr=rr(ours, gl), cos=cosine(ours, gl),
                    ours=int(np.argmax(ours)), gold=int(np.argmax(gl))))
    if keep is not None:  # our own accumulated per-layer inputs for the hybrid mode
        for L in range(m.L):
            keep[L] = (m.taps["ple.in"] if L == 1 else m.taps[f"L{L:02d}.attn_hc.state_in"]).clone()
    m.taps = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tf", default="p0,p1,p2")
    ap.add_argument("--hybrid", default="")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--acc", default="")
    ap.add_argument("--greedy", default="")
    ap.add_argument("--greedy-n", type=int, default=64)
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--fast", action="store_true", help="Q4: run prefill / layers / moe on the fast kernels")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--moe-mode", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--gdn-fast", action="store_true", help="Q3: run the GDN recurrence of the reference path with the new fast kernel")
    a = ap.parse_args()
    g = Golden(a.goldens)
    m = CudaModel(a.model, kv_fp8=a.kv_fp8, fast=a.fast, chunk=a.chunk, moe_mode=a.moe_mode, max_seq=a.max_seq)
    if a.gdn_fast:
        m.eng.set_gdn_fast_rec(True)
    layers = list(range(m.L)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    res, extra = [], dict(moe_mode=a.moe_mode, kv_fp8=a.kv_fp8, gdn_fast=a.gdn_fast)
    t0 = time.time()

    def dump():
        json.dump(dict(results=res, extra=extra), open(a.out, "w"), indent=1)

    for p in [x for x in a.tf.split(",") if x]:
        teacher_forced(m, g, p, layers, res)
        print(f"teacher-forced {p} done {time.time() - t0:.0f}s", flush=True)
        dump()
    for p in [x for x in a.hybrid.split(",") if x]:
        keep = {}
        accumulated(m, g, p, res, extra, keep)
        print(f"accumulated(for hybrid) {p} done {time.time() - t0:.0f}s", flush=True)
        teacher_forced(m, g, p, layers, res, ctx_states=keep)
        del keep
        print(f"hybrid teacher-forced {p} done {time.time() - t0:.0f}s", flush=True)
        dump()
    for p in [x for x in a.acc.split(",") if x]:
        accumulated(m, g, p, res, extra)
        print(f"accumulated {p} done {time.time() - t0:.0f}s", flush=True)
        dump()
    for p in [x for x in a.greedy.split(",") if x]:
        G.greedy(m, g, p, a.greedy_n, res)
        print(f"greedy {p} done {time.time() - t0:.0f}s", flush=True)
        dump()
    bad = [r for r in res if not r["ok"]]
    print(f"TOTAL {len(res)} checks, {len(bad)} failing")
    for r in bad[:80]:
        print("FAIL", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    dump()


if __name__ == "__main__":
    main()
