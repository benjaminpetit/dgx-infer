#!/usr/bin/env python3
"""Certified screening lm_head study (docs/qwen4_screen_head_plan.md), offline analysis. CPU only (torch on CPU), no GPU lock needed.

Inputs: <dir>/decode.bin + index.json (q4m_screen_dump.py: lm_head input f.bi and the kernel's own bf16 logits per T = 1 decode step) and
<dir>/tf_hidden.npy (teacher-forced prompt rows). The lm_head weight is read from the checkpoint.

1. Reference: the decode records carry the kernel's logits (bit for bit). An emulation of the kernel's fp32 order (lane l sums k = 256 i + 8 l + j for
   i = 0..7, j = 0..7 in that order with fmaf, then the xor butterfly 16, 8, 4, 2, 1, then bf16 RN) is checked bitwise against them on --n-emul rows.
   Teacher-forced rows use bf16(fp32 GEMM) as the reference (their exact float is irrelevant for set sizes; the bound check uses decode rows only).
2. Screen W8 = MXFP8 (e4m3, ue8m0 scale per 32 k, scale 2^ceil(log2(amax / 448)): no saturation). Bound variants for R >= sum_k |h_k| |W_k - W8_k|:
     elem   : sum |h_k| hu(W8_k), hu = half e4m3 ulp of W8's binade (x scale); derivable from the stored byte, one extra accumulator
     a16    : (1/16) sum |h_k||W8_k| + 2^-10 sum_blk s_blk |h_blk|_1, i.e. one extra accumulator A = sum |h||W8| (plus a 64-term dot per row)
     blkmax : sum_blk e_blk |h_blk|_1, e_blk = max |W - W8| over the block rounded up to a power of two (a 15.9 MB ue8m0 table)
     rowmax : |h|_1 max_k |W_k - W8_k| per row
     ideal  : sum |h_k| |W_k - W8_k| exactly (not implementable without storing the residual; the floor of any worst-case bound)
   E = R + gamma_2048 (2 A + R) + 2^-130, interval [bf16_rd(Q - E), bf16_ru(Q + E)] of the reference bf16 logit, Q = h . W8 in fp32.
3. Candidate sets per policy, checked against the exact reference, and the timing model.
usage: python3 tools/q4m_cuda/q4m_screen_analyze.py --dir build/screen --ckpt /model --out build/screen/analysis.json"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

H, V = 2048, 248320
LN_W0 = math.log(2.0 ** -41)  # top_p integer weight __float2ull_rn(expf(d) * 2^40) is 0 iff expf(d) <= 2^-41
MARGIN = 1e-3                 # processed-logit slack for the expf error (2 ulp) and the fp32 subtraction
GAMMA = 2048 * 2.0 ** -24 / (1 - 2048 * 2.0 ** -24)
VARIANTS = ["elem", "a16", "blkmax", "rowmax", "ideal", "i8", "i8p2", "i8ideal"]


def bf16_bits_to_f32(u16):
    return torch.from_numpy(np.ascontiguousarray(u16).astype(np.int32) << 16).view(torch.float32)


def bf16_key(b):  # order-preserving integer key of bf16 tensors (int32)
    bits = b.view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where((bits & 0x8000) != 0, 0xFFFF - bits, bits | 0x8000)


def key_bf16(k):
    bits = torch.where(k >= 0x8000, k & 0x7FFF, 0xFFFF - k)
    return (bits.to(torch.int32) << 16).view(torch.float32)


def bf16_dir(x64, up):  # directed rounding of float64 to the bf16 grid (returned as float32 values)
    b = x64.to(torch.bfloat16)
    bf = b.to(torch.float64)
    k = bf16_key(b)
    if up:
        k = torch.where(bf < x64, k + 1, k)
    else:
        k = torch.where(bf > x64, k - 1, k)
    return key_bf16(k)


def load_w(ckpt):
    from safetensors import safe_open
    idx = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ckpt, idx["lm_head.weight"]), "pt") as f:
        w = f.get_tensor("lm_head.weight")
    assert w.dtype == torch.bfloat16 and tuple(w.shape) == (V, H), (w.dtype, w.shape)
    return w


def quant_mxfp8(W, rows=16384):  # W float32 [V, H] -> W8 (float32 values), per-element half ulp hu, block scales s [V, 64], |W - W8|
    W8 = torch.empty_like(W)
    hu = torch.empty_like(W)
    d = torch.empty_like(W)
    s_all = torch.empty(V, H // 32)
    for r0 in range(0, V, rows):
        Wb = W[r0:r0 + rows].view(-1, H // 32, 32)
        amax = Wb.abs().amax(-1)
        e = torch.ceil(torch.log2(torch.clamp(amax, min=2.0 ** -126) / 448.0))
        s = torch.ldexp(torch.ones_like(amax), e.to(torch.int32))  # exact powers of two (ue8m0 range)
        q = Wb / s[..., None]
        eq = torch.floor(torch.log2(torch.clamp(q.abs(), min=2.0 ** -6)))  # binade, subnormals at -6
        ulp = torch.ldexp(torch.ones_like(q), (eq - 3).to(torch.int32))
        q8 = torch.round(q / ulp) * ulp  # round half to even
        assert float(q8.abs().max()) <= 448.0
        e8 = torch.floor(torch.log2(torch.clamp(q8.abs(), min=2.0 ** -6)))
        n = Wb.shape[0]
        hu[r0:r0 + n] = (torch.ldexp(torch.ones_like(q8), (e8 - 4).to(torch.int32)) * s[..., None]).view(n, H)
        W8[r0:r0 + n] = (q8 * s[..., None]).view(n, H)
        d[r0:r0 + n] = (W[r0:r0 + n] - W8[r0:r0 + n]).abs()
        s_all[r0:r0 + n] = s
    assert bool((d <= hu).all()), "half-ulp bound violated"
    return W8, hu, s_all, d


def quant_int8(W, pow2, rows=16384):  # per-32 block INT8: q in [-127, 127], scale s = amax / 127 rounded up to bf16 (or to a power of two)
    W8 = torch.empty_like(W)
    s_all = torch.empty(V, H // 32)
    emax = 0.0
    for r0 in range(0, V, rows):
        Wb = W[r0:r0 + rows].view(-1, H // 32, 32)
        amax = Wb.abs().amax(-1)
        s = torch.clamp(amax, min=2.0 ** -120) / 127.0
        if pow2:
            s = torch.ldexp(torch.ones_like(s), torch.ceil(torch.log2(s)).to(torch.int32))
        else:  # round up to bf16
            sb = s.to(torch.bfloat16).to(torch.float32)
            s = torch.where(sb < s, (sb.view(torch.int32) + 0x10000).view(torch.float32), sb)
        q = torch.clamp(torch.round(Wb / s[..., None]), -127, 127)
        n = Wb.shape[0]
        W8[r0:r0 + n] = (q * s[..., None]).view(n, H)  # exact: 7-bit integer x bf16 / power of two
        s_all[r0:r0 + n] = s
        err = (Wb - q * s[..., None]).abs() / s[..., None]
        emax = max(emax, float(err.max()))
    assert emax <= 0.5 * (1 + 2.0 ** -8), emax  # |W - q s| <= s / 2 (W / s division rounding is far below this slack)
    return W8, s_all, emax


def emulate_ref(h, W):  # the kernel's exact order (fast_gemv / spec_gemv BF16 K = 2048), one row
    Wr = W.view(V, 8, 32, 8)
    hr = h.view(8, 32, 8)
    acc = torch.zeros(V, 32, dtype=torch.float32)
    for i in range(8):
        for j in range(8):
            acc = acc + hr[i, :, j][None, :] * Wr[:, i, :, j]  # product exact (bf16 x bf16), add RN = fmaf
    lanes = torch.arange(32)
    for o in (16, 8, 4, 2, 1):
        acc = acc + acc[:, lanes ^ o]
    return acc[:, 0].to(torch.bfloat16).to(torch.float32)


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="build/screen")
    ap.add_argument("--ckpt", default="/model")
    ap.add_argument("--out", default="build/screen/analysis.json")
    ap.add_argument("--n-emul", type=int, default=48)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-decode", type=int, default=0)
    ap.add_argument("--max-tf", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--nucleus-every", type=int, default=4, help="nucleus sizes (information only, a sort per row) on every n-th batch")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    index = json.load(open(os.path.join(a.dir, "index.json")))
    rec = np.memmap(os.path.join(a.dir, "decode.bin"), dtype=np.uint16, mode="r").reshape(-1, H + V)
    nd = rec.shape[0] if not a.max_decode else min(a.max_decode, rec.shape[0])
    tfh = np.load(os.path.join(a.dir, "tf_hidden.npy"))
    nt = tfh.shape[0] if not a.max_tf else min(a.max_tf, tfh.shape[0])
    print(f"decode records {rec.shape[0]} (using {nd}), teacher-forced rows {tfh.shape[0]} (using {nt})", flush=True)

    W = load_w(a.ckpt).to(torch.float32)
    W8, hu, s, d = quant_mxfp8(W)
    print(f"quantised in {time.time() - t0:.0f} s; mean |dW|/hu {float((d / hu).mean()):.3f}", flush=True)
    # per-variant weight-side tensors (transposed views: no copies)
    eblk = d.view(V, H // 32, 32).amax(-1)
    eblk = torch.where(eblk > 0, torch.ldexp(torch.ones_like(eblk), torch.ceil(torch.log2(torch.clamp(eblk, min=2.0 ** -140))).to(torch.int32)), eblk)
    rowmax = d.amax(-1)
    absW8 = W8.abs()
    I8 = {}
    for tag, p2 in (("i8", False), ("i8p2", True)):
        Wi, si, em = quant_int8(W, p2)
        I8[tag] = (Wi, Wi.abs(), si * 0.5 * (1 + 2.0 ** -8))  # per-block bound s/2 (with slack)
        print(f"int8 {tag}: max |dW| / s = {em:.4f}", flush=True)
    dI8 = (W - I8["i8"][0]).abs()
    print(f"weight tensors ready {time.time() - t0:.0f} s", flush=True)

    out = dict(meta=dict(nd=nd, nt=nt, gamma=GAMMA), emul=None, rows=[])
    # 1. the emulation of the kernel order against the kernel's own logits
    if a.n_emul:
        sel = np.linspace(0, nd - 1, a.n_emul).astype(int)
        nbad = 0
        for r in sel:
            h = bf16_bits_to_f32(rec[r, :H])
            ref = bf16_bits_to_f32(rec[r, H:])
            em = emulate_ref(h, W)
            nbad += int((em.view(torch.int32) != ref.view(torch.int32)).sum())
        out["emul"] = dict(rows=len(sel), mismatching_logits=nbad)
        print(f"emulation vs kernel: {len(sel)} rows, {nbad} mismatching logits ({time.time() - t0:.0f} s)", flush=True)

    viol = {v: 0 for v in VARIANTS}
    tight = {v: 0.0 for v in VARIANTS}
    rows_meta = [("decode", i, index["decode"][i]) for i in range(nd)] + [("tf", i, index["tf"][i]) for i in range(nt)]
    for b0 in range(0, len(rows_meta), a.batch):
        chunk = rows_meta[b0:b0 + a.batch]
        hs = []
        refs = []
        for src, i, _m in chunk:
            hs.append(rec[i, :H] if src == "decode" else tfh[i])
        hb = bf16_bits_to_f32(np.stack(hs))
        B = hb.shape[0]
        habs = hb.abs()
        hb1 = habs.view(B, H // 32, 32).sum(-1)  # block L1 norms [B, 64]
        Q = hb @ W8.t()
        A = habs @ absW8.t()
        Rv = dict(elem=habs @ hu.t(), a16=A / 16 + (2.0 ** -10) * (hb1 @ s.t()), blkmax=hb1 @ eblk.t(), rowmax=habs.sum(-1, keepdim=True) * rowmax[None, :],
                  ideal=habs @ d.t())
        QA = {vn: (Q, A) for vn in Rv}
        for tag in ("i8", "i8p2"):
            Wi, Wia, hb_s = I8[tag]
            QA[tag] = (hb @ Wi.t(), habs @ Wia.t())
            Rv[tag] = hb1 @ hb_s.t()
        QA["i8ideal"] = QA["i8"]
        Rv["i8ideal"] = habs @ dI8.t()
        ref_gemm = None
        for bi, (src, i, _m) in enumerate(chunk):
            if src == "decode":
                refs.append(bf16_bits_to_f32(rec[i, H:]))
            else:
                if ref_gemm is None:
                    ref_gemm = (hb @ W.t()).to(torch.bfloat16).to(torch.float32)
                refs.append(ref_gemm[bi])
        ref = torch.stack(refs)
        for vn in VARIANTS:
            Q64 = QA[vn][0].to(torch.float64)
            A = QA[vn][1]
            R = Rv[vn].to(torch.float64)
            E = (R + GAMMA * (2 * A.to(torch.float64) + R)) * (1 + 2.0 ** -20) + 2.0 ** -130
            lo = bf16_dir(Q64 - E, up=False)
            hi = bf16_dir(Q64 + E, up=True)
            viol[vn] += int(((ref < lo) | (ref > hi)).sum())
            tight[vn] = max(tight[vn], float(((ref.to(torch.float64) - Q64).abs() / E).max()))
            Rv[vn] = (lo, hi, E)
        # policies, vectorised over the batch
        r = ref
        mxr = r.max(1, keepdim=True).values
        am = torch.argmax(r, 1)  # first maximal index = the kernel's tie rule
        r20 = torch.topk(r, 20, dim=1).values[:, -1:]
        orc = {}
        for T, tag in ((1.0, "T1"), (0.7, "T0.7")):
            ee = torch.exp(r / T - mxr / T)
            orc[f"need_{tag}"] = ee * 2.0 ** 40 > 0.5
            orc[f"oracle_w>0_{tag}"] = orc[f"need_{tag}"].sum(1)
        info = (b0 // a.batch) % a.nucleus_every == 0
        if info:
            for T, p, tag in ((1.0, 0.95, "nucleus_T1_p0.95"), (0.7, 0.9, "nucleus_T0.7_p0.9")):
                pr = torch.softmax(r.to(torch.float64) / T, 1)
                ps = torch.sort(pr, 1, descending=True).values
                orc[tag] = (torch.cumsum(ps, 1) < p).sum(1) + 1
        per = {}
        for vn in VARIANTS:
            lo, hi, E = Rv[vn]
            M = lo.max(1, keepdim=True).values
            cg = hi >= M
            ok = cg.gather(1, am[:, None]).flatten()
            am2 = torch.argmax(torch.where(cg, r, torch.tensor(-float("inf"))), 1)
            ok &= am2 == am
            L20 = torch.topk(lo, 20, dim=1).values[:, -1:]
            ck = hi >= L20
            ok &= (ck | (r < r20)).all(1)
            res = dict(E_med=E.median(1).values, E_max=E.max(1).values, greedy=cg.sum(1), topk20=ck.sum(1))
            for T, tag in ((1.0, "T1"), (0.7, "T0.7")):
                cp = (hi - M) / T > LN_W0 - MARGIN
                ok &= (cp | ~orc[f"need_{tag}"]).all(1)
                res[f"topp_{tag}"] = cp.sum(1)
                res[f"minp0.05_{tag}"] = ((hi - M) / T >= math.log(0.05) - MARGIN).sum(1)
                res[f"untrunc_{tag}"] = ((hi - M) / T > -104.5).sum(1)
            res["ok"] = ok
            per[vn] = res
        for bi, (src, i, m) in enumerate(chunk):
            row = dict(src=src, cat=m["cat"], mode=m.get("mode", "tf"), prompt=m["prompt"], ties_at_max=int((r[bi] == mxr[bi]).sum()))
            for k in ("oracle_w>0_T1", "oracle_w>0_T0.7") + (("nucleus_T1_p0.95", "nucleus_T0.7_p0.9") if info else ()):
                row[k] = int(orc[k][bi])
            for vn in VARIANTS:
                row[vn] = {k: (float(v[bi]) if v.dtype.is_floating_point else int(v[bi])) for k, v in per[vn].items()}
            out["rows"].append(row)
        done = b0 + len(chunk)
        if (b0 // a.batch) % 10 == 0:
            print(f"{done}/{len(rows_meta)} rows  {time.time() - t0:.0f} s  viol {viol}", flush=True)
    out["violations"] = viol
    out["max_err_over_E"] = tight
    json.dump(out, open(a.out, "w"))
    print(f"violations {viol}\nmax |ref - Q| / E {tight}\n{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
