#!/usr/bin/env python3
"""SH2 (docs/qwen4_screen_head_plan.md section 6): offline identity + adversarial stress test of the screening lm_head through Engine.screen_probe.
GPU window; DGXI_SCREEN_HEAD=1 (and optionally DGXI_SCREEN_CHECK=1: every launch also runs the full head and counts bound violations lo <= ref <= hi).
Modes (--mode, comma list):
  real   real hidden rows of build/screen/decode.bin (groups of T = 1..8): greedy argmax of the screened pipeline == the full head's; sampled policies
         (top_k, min_p, penalties, greedy-with-penalties): the K2 sampler's processed distribution p (bitwise), pacc / res / full on the screened logits
         == the same on the full logits
  adv    adversarial hidden rows: exact ties and 1-ulp near-ties at the argmax (a perturbation of a real row along W_a - W_b), a single-element h (the
         logits are the weights themselves: massive ties at the K-th boundary for top_k), rows aligned with the INT8 quantisation error, NaN / inf / 3e37
Pass: every comparison identical; with check mode the violation counter stays 0.
usage: q4m_screen_probe.py --model /model --data build/screen --mode real,adv --out FILE"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
H, V = 2048, 248320


def f32(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def u16(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    b = x.view(np.uint32)
    r = ((b >> 16) & 1) + 0x7FFF  # RN-even
    out = ((b + r) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    out[nan] = 0x7FC0
    return out


class T:
    def __init__(s, eng):
        s.e = eng
        s.n = 0
        s.bad = []
        s.fb = 0
        s.ncand = []

    def greedy(s, h, tag):
        R = len(h)
        o = s.e.screen_probe(h, False, np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(R, np.int32))
        s.n += 1
        s.fb += o["fallback"]
        s.ncand += list(o["ncand"])
        if not np.array_equal(o["tok_full"][:R], o["tok_scr"][:R]):
            s.bad.append((tag, "tok", o["tok_full"][:R].tolist(), o["tok_scr"][:R].tolist()))
        return o

    def sampled(s, h, tag, rng, **kw):
        R = len(h)
        counts = np.zeros(V, np.int32)
        idx = rng.integers(0, 50000, 3000)
        np.add.at(counts, idx, 1)
        pbits = rng.integers(0, 2**31, V // 32 + 2, dtype=np.int64).astype(np.int32)
        vtok = rng.integers(0, 50000, R).astype(np.int32)
        o = s.e.screen_probe(h, True, counts, pbits, vtok, **{k: v for k, v in kw.items() if k != "seed"})
        s.n += 1
        s.fb += o["fallback"]
        s.ncand += list(o["ncand"])
        res = []
        for key in ("logits_full", "logits_scr"):
            res.append(s.e.sampler_test(np.ascontiguousarray(o[key]), counts, pbits, vtok, 7, seed=kw.get("seed", 5), **{k: v for k, v in kw.items() if k != "seed"}))
        a, b = res
        for k in ("p", "pacc", "res", "full"):
            if not np.array_equal(a[k].view(np.uint32) if a[k].dtype == np.float32 else a[k], b[k].view(np.uint32) if b[k].dtype == np.float32 else b[k]):
                s.bad.append((tag, k, str(kw)))
        return o


POLS = [
    dict(temperature=1.0, top_k=20),
    dict(temperature=1.0, top_k=20, top_p=0.95),
    dict(temperature=0.7, top_k=50, top_p=0.9),
    dict(temperature=1.0, min_p=0.05),
    dict(temperature=1.0, top_k=20, min_p=0.1),
    dict(temperature=0.8, top_k=40, repetition_penalty=1.15, presence_penalty=0.3, frequency_penalty=0.2),
    dict(temperature=0.0, repetition_penalty=1.2),
    dict(temperature=0.0, presence_penalty=0.5, frequency_penalty=0.1),
    dict(temperature=1.3, top_k=1000),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--data", default="build/screen")
    ap.add_argument("--mode", default="real,adv")
    ap.add_argument("--groups", type=int, default=160)
    ap.add_argument("--out", default="build/sh2_probe.json")
    a = ap.parse_args()
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=2048, arena_mib=2048)
    assert eng.screen_ready(), "set DGXI_SCREEN_HEAD=1"
    t = T(eng)
    rng = np.random.default_rng(7)
    mm = np.memmap(os.path.join(a.data, "decode.bin"), dtype=np.uint16, mode="r").reshape(-1, H + V)
    nrec = mm.shape[0]
    modes = a.mode.split(",")
    t0 = time.time()
    summary = {}
    if "real" in modes:
        for g in range(a.groups):
            Tn = 1 + g % 8
            i0 = int(rng.integers(0, nrec - 8))
            h = np.ascontiguousarray(mm[i0:i0 + Tn, :H])
            t.greedy(h, f"real_greedy g{g} T{Tn}")
            pol = POLS[g % len(POLS)]
            t.sampled(h, f"real_samp g{g} T{Tn} {pol}", rng, seed=g, **pol)
        print("real done", t.n, "bad", len(t.bad), "fallbacks", t.fb, flush=True)
    if "adv" in modes:
        from safetensors import safe_open
        import torch
        idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
        with safe_open(os.path.join(a.model, idx["lm_head.weight"]), "pt") as f:
            W = f.get_tensor("lm_head.weight").float()
        # 1. exact ties / near ties at the argmax: h' = h + alpha (W_a - W_b), a < b (and a > b)
        ties = near = 0
        for trial in range(240):
            i0 = int(rng.integers(0, nrec))
            h = f32(mm[i0, :H]).copy()
            lg = (W @ torch.from_numpy(h)).numpy()
            top = np.argsort(-lg)[:6]
            a_, b_ = [int(x) for x in rng.choice(top, 2, replace=False)]
            d = (W[a_] - W[b_]).numpy()
            gap = lg[a_] - lg[b_]
            nd = float(np.dot(d, d))
            for alpha in (-gap / nd, -gap / nd * (1 + 2 ** -9), -gap / nd * (1 - 2 ** -9), -gap / nd * (1 + 2 ** -7), -gap / nd * (1 + 2 ** -11)):
                h2 = u16(h + alpha * d)
                o = t.greedy(h2[None, :], f"adv_tie {trial} {a_} {b_}")
                lf = f32(o["logits_full"][0])
                mx = lf.max()
                c = int((lf == mx).sum())
                ties += c >= 2
                bits = o["logits_full"][0].astype(np.int64)
                order = np.argsort(-lf)[:2]
                near += (c == 1 and abs(int(bits[order[0]]) - int(bits[order[1]])) == 1)
        print("tie rows", ties, "near rows", near, flush=True)
        summary["tie_rows"] = int(ties)
        summary["near_rows"] = int(near)
        # 2. single-element h: the logits are the (bf16) weights of one column: massive ties at the K-th boundary
        for trial in range(120):
            k = int(rng.integers(0, H))
            h = np.zeros((1 + trial % 4, H), np.float32)
            for r in range(len(h)):
                h[r, int(rng.integers(0, H)) if r else k] = float(rng.choice([1.0, -1.0, 0.5, 3.0]))
            h = u16(h)
            t.greedy(h, f"adv_col {trial}")
            for pol in (POLS[0], POLS[3], POLS[4], POLS[5], POLS[6]):
                t.sampled(h, f"adv_col_samp {trial} {pol}", rng, seed=trial, **pol)
        # 3. rows aligned with the INT8 quantisation error of a top token
        Wn = W.numpy()
        for trial in range(60):
            i0 = int(rng.integers(0, nrec))
            h = f32(mm[i0, :H]).copy()
            lg = (W @ torch.from_numpy(h)).numpy()
            v = int(np.argsort(-lg)[int(rng.integers(0, 3))])
            w = Wn[v].reshape(64, 32)
            am = np.abs(w).max(1, keepdims=True)
            e = np.ceil(np.log2(np.maximum(am, 1e-30) / 127))
            s = 2.0 ** e
            dW = (w - np.clip(np.rint(w / s), -127, 127) * s).reshape(-1)
            h2 = u16(np.sign(dW) * np.abs(h) * 4.0)
            t.greedy(h2[None, :], f"adv_align {trial}")
            t.sampled(h2[None, :], f"adv_align_samp {trial}", rng, seed=trial, **POLS[0])
        # 4. non-finite and huge rows: must take the fallback and equal the full head
        for kind in ("nan", "inf", "-inf", "3e37", "1e30", "mixed"):
            i0 = int(rng.integers(0, nrec))
            h = f32(mm[i0, :H]).copy()
            pos = int(rng.integers(0, H))
            if kind == "nan": h[pos] = np.nan
            elif kind == "inf": h[pos] = np.inf
            elif kind == "-inf": h[pos] = -np.inf
            elif kind == "3e37": h *= 3e37 / max(np.abs(h).max(), 1e-9)
            elif kind == "1e30": h *= 1e30 / max(np.abs(h).max(), 1e-9)
            else:
                h[pos] = np.nan
                h[(pos + 7) % H] = np.inf
            fb0 = t.fb
            o = t.greedy(u16(h)[None, :], f"adv_nonfinite {kind}")
            summary[f"nonfinite_{kind}_fallback"] = int(t.fb - fb0)
            t.sampled(u16(h)[None, :], f"adv_nonfinite_samp {kind}", rng, seed=1, **POLS[0])
    st = eng.screen_stats(False)
    nc = np.array(t.ncand) if t.ncand else np.zeros(1)
    out = dict(probes=t.n, mismatches=len(t.bad), fallbacks=t.fb, cand_median=float(np.median(nc)), cand_max=int(nc.max()), stats=st, summary=summary,
               bad=[str(b) for b in t.bad[:40]], secs=time.time() - t0)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "bad"}, indent=1))
    for b in t.bad[:10]:
        print("MISMATCH", b)
    sys.exit(1 if t.bad else 0)


if __name__ == "__main__":
    main()
