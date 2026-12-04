#!/usr/bin/env python3
"""Q1 gates: tools/q4m_ref/ref_forward.py against the vLLM goldens (goldens/q4m/<run>):
  * teacher-forced per-layer diffs (p0, p1, p2 have all rows): feed golden `attn_hc.state_in` (layer 1: `ple.in`) to layer L of
    the reference and compare every tapped sub-output; gate cos >= 0.999 and rel-rms <= 1e-2 per tensor, router sets 100 %
    (excused only when the swapped-in logit is within 1 bf16 ulp of the k-th), PLE rows bit-exact;
  * accumulated full forward on every prompt (p3, p4 keep the last 64 rows): last-64-row cos / rel-rms of post_state per layer,
    final mixer_out, c0 logits argmax;
  * greedy decode of the golden prompts: all tokens equal, first divergence allowed only inside a 0.05 nat rank-0/rank-1 gap.
usage: q4m_gates.py --model DIR --goldens goldens/q4m/cutlass_a --out build/q4m/gates_<tag>.json [--prompts p0,p1,p2] [--greedy p0,p1]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_forward import RefModel, BF  # noqa: E402

P_ = "model.language_model."


def u16_to_f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


class Golden:
    def __init__(self, root):
        self.root = root
        self.man = json.load(open(os.path.join(root, "manifest.json")))

    def tok(self, p):
        return json.load(open(os.path.join(self.root, p, "tokens.json")))

    def has(self, p, key):
        return key in self.man["prompts"][p]["tensors"]

    def get(self, p, key):
        e = self.man["prompts"][p]["tensors"][key]
        a = np.load(os.path.join(self.root, p, e["file"]))
        if e["dtype"] == "bfloat16":
            a = u16_to_f32(a)
        return a, e


def rr(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    den = np.sqrt(np.mean(b * b))
    return float(np.sqrt(np.mean((a - b) ** 2)) / den) if den > 0 else float(np.sqrt(np.mean((a - b) ** 2)))


def cosine(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else 1.0


def to_np(t):
    return t.detach().float().cpu().numpy()


def cmp(res, name, ref, gold, gate_rr=1e-2, gate_cos=0.999):
    if ref.ndim >= 2 and ref.shape[0] != gold.shape[0] and ref.shape[0] > gold.shape[0]:
        ref = ref[-gold.shape[0]:]  # the golden keeps only the last rows of bulky tensors for long prompts
    r, c = rr(ref, gold), cosine(ref, gold)
    bit = float(np.mean(ref.astype(np.float32).view(np.uint32) == gold.astype(np.float32).view(np.uint32)))
    ok = (r <= gate_rr) and (c >= gate_cos)
    res.append(dict(name=name, rr=r, cos=c, bit_equal=bit, gate_rr=gate_rr, ok=bool(ok)))
    return ok


def set_match(ids_a, ids_b, logits_gold):
    ok = 0
    for r in range(ids_a.shape[0]):
        sa, sb = set(ids_a[r].tolist()), set(ids_b[r].tolist())
        if sa == sb:
            ok += 1
            continue
        l = logits_gold[r]
        kth = np.sort(l)[-ids_a.shape[1]]
        ulp = abs(kth) * 2.0 ** -7
        if all(abs(l[i] - kth) <= ulp for i in (sa ^ sb)):
            ok += 1
    return ok / ids_a.shape[0]


def teacher_forced(m, g, p, layers, res):
    tk = g.tok(p)
    ids = torch.tensor(tk["input_ids"], dtype=torch.int64)
    T = len(ids)
    pos = torch.arange(T, device=m.dev)
    for L in layers:
        m.reset()
        m.taps = {}
        key = "L01.ple.in" if L == 1 else f"L{L:02d}.attn_hc.state_in"
        key = "c0/" + key
        X, _ = g.get(p, key)
        Xt = torch.from_numpy(X).to(m.dev).to(BF)
        m.tap = True
        out = m.layer(L, Xt, ids.to(m.dev), pos)
        tp1 = {k: v for k, v in m.taps.items() if not (k.endswith("post_state") or ".moe." in k or "router" in k or k.endswith("moe.out"))}
        tp1_full = dict(m.taps)
        # second teacher-forced segment: MoE + combine from the GOLDEN mlp-HC tensors (isolates MoE noise from attention noise)
        gB = g.get(p, f"c0/L{L:02d}.mlp_hc.block_input")[0]
        gS = g.get(p, f"c0/L{L:02d}.mlp_hc.state_in")[0]
        gI = g.get(p, f"c0/L{L:02d}.mlp_hc.inj_logits")[0]
        m.taps = {}
        routed, shared, gl = m.moe(L, torch.from_numpy(gB).to(m.dev).to(BF))
        blk_out = routed.float() + torch.sigmoid(gl.float()) * shared.float()
        w2 = 2.0 * torch.sigmoid(torch.from_numpy(gI).to(m.dev).float() / m.S)
        Xs = torch.from_numpy(gS).to(m.dev).float().view(T, m.S, -1)
        post_tf = (Xs + blk_out.unsqueeze(1) * w2.unsqueeze(-1)).reshape(T, -1).to(BF)
        tp2 = dict(m.taps)
        tp2[f"L{L:02d}.post_state"] = post_tf
        tp2[f"L{L:02d}.moe.out"] = blk_out.to(BF)
        m.tap = False
        tag = f"{p}.L{L:02d}"
        tp = {k: v for k, v in m.taps.items()}
        tp.update(tp2)
        tp.update(tp1)

        def gold(name):
            k = f"c0/L{L:02d}.{name}"
            return g.get(p, k)[0] if g.has(p, k) else None

        for ours, theirs, grr in (("attn_hc.block_input", "attn_hc.block_input", 2e-3), ("attn_hc.inj_logits", "attn_hc.inj_logits", 2e-3),
                                  ("attn.out", "attn.out", 1e-2), ("mlp_hc.state_in", "mlp_hc.state_in", 1e-2),
                                  ("mlp_hc.block_input", "mlp_hc.block_input", 1e-2), ("moe.routed", "moe.routed", 1e-2),
                                  ("moe.shared_raw", "moe.shared_raw", 1e-2), ("moe.out", "moe.out", 1e-2),
                                  ("gdn.core_out_prenorm", "gdn.core_out_prenorm", 1e-2), ("gdn.out_proj_in", "gdn.out_proj_in", 1e-2),
                                  ("attn.o_proj_in", "attn.o_proj_in", 1e-2), ("post_state", "post_state", 1e-2)):
            gv = gold(theirs)
            tv = tp.get(f"L{L:02d}.{ours}")
            if gv is None or tv is None:
                continue
            cmp(res, f"{tag}.{ours}", to_np(tv), gv, grr)
        if not m.is_attn[L]:  # isolate the MXFP8 out_proj: golden out_proj_in -> our out_proj vs golden attn.out
            gi, go = gold("gdn.out_proj_in"), gold("attn.out")
            if gi is not None and go is not None:
                with torch.no_grad():
                    o = m.linear(f"{P_}layers.{L}.linear_attn.out_proj", torch.from_numpy(gi).to(m.dev).to(BF))
                cmp(res, f"{tag}.gdn.outproj_from_golden_in", to_np(o), go[-gi.shape[0]:], 1e-2)
        if L == 1:
            gk = lambda n: g.get(p, "c0/L01." + n)[0] if g.has(p, "c0/L01." + n) else None
            for ours, theirs, grr in (("ple.out", "ple.out", 1e-2), ("ple.kv_proj", "ple.kv_proj", 1e-2)):
                gv, tv = gk(theirs), tp.get(ours)
                if gv is not None and tv is not None:
                    cmp(res, f"{tag}.{ours}", to_np(tv), gv, grr)
            # PLE rows: the golden stores the raw fp8 rows (float8 bytes); ours is bf16(e4m3*scale): decode golden the same way
            gk8, e = g.get(p, "c0/L01.ple.ngram_embedding") if g.has(p, "c0/L01.ple.ngram_embedding") else (None, None)
            if gk8 is not None:
                # stored as raw uint8 e4m3 bytes (dtype float8_e4m3fn); decode and scale
                raw = np.load(os.path.join(g.root, p, e["file"]))
                lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(BF)
                dec = (lut[torch.from_numpy(raw.astype(np.int64))] * m.ple["scale"].cpu()).to(BF).float().numpy()
                cmp(res, f"{tag}.ple.rows_bit_exact", to_np(tp["ple.ngram_embedding"]), dec, 0.0, 1.0)
        # router sets
        gid = gold("router_topk_ids")
        gl = gold("router_logits")
        tid = tp.get(f"L{L:02d}.router_topk_ids")
        if gid is not None and tid is not None:
            frac = set_match(tid.cpu().numpy(), gid, gl)
            res.append(dict(name=f"{tag}.router_set_match", frac=frac, ok=frac >= 1.0))
            gw = gold("router_topk_weights")
            # weights compared in id order of the golden
            tw = tp[f"L{L:02d}.router_topk_weights"].cpu().numpy()
            tidn = tid.cpu().numpy()
            sw = np.zeros_like(gw)
            for r in range(tw.shape[0]):
                d = {int(i): w for i, w in zip(tidn[r], tw[r])}
                sw[r] = [d.get(int(i), 0.0) for i in gid[r]]
            res.append(dict(name=f"{tag}.router_weights_rr", rr=rr(sw, gw), ok=rr(sw, gw) <= 1e-3))
        # GDN end states
        if not m.is_attn[L] and L in m.gdn_state:
            cs, ss = m.gdn_state[L]
            for nm, tv in (("gdn.ssm_state_after", ss),):
                gv = gold(nm)
                if gv is not None:
                    cmp(res, f"{tag}.{nm}", to_np(tv.transpose(1, 2)), gv, 1e-2)  # ours [h, k, v]; vLLM [h, v, k]
        if m.dev != "cpu":
            torch.cuda.empty_cache()


def accumulated(m, g, p, res, extra):
    tk = g.tok(p)
    ids = torch.tensor(tk["input_ids"], dtype=torch.int64)
    m.reset()
    m.taps = {}
    m.tap = True
    t0 = time.time()
    blk, lg = m.forward(ids)
    m.tap = False
    extra[f"{p}.prefill_s"] = round(time.time() - t0, 1)
    T = len(ids)
    for L in range(m.L):
        k = f"c0/L{L:02d}.post_state"
        if not g.has(p, k):
            continue
        gv, e = g.get(p, k)
        first = e["positions_kept"][0]
        tv = to_np(m.taps[f"L{L:02d}.post_state"])[first:]
        cmp(res, f"{p}.acc.L{L:02d}.post_state", tv, gv, 1.0, 0.99)
    gv, e = g.get(p, "c0/final.mixer_out")
    cmp(res, f"{p}.acc.final.mixer_out", to_np(blk)[e["positions_kept"][0]:], gv, 1.0, 0.99)
    gl, _ = g.get(p, "c0/logits")
    ours = to_np(lg)
    res.append(dict(name=f"{p}.acc.logits_argmax", ok=bool(int(np.argmax(ours)) == int(np.argmax(gl))), rr=rr(ours, gl), cos=cosine(ours, gl),
                    ours=int(np.argmax(ours)), gold=int(np.argmax(gl))))
    return lg


def greedy(m, g, p, n, res):
    tk = g.tok(p)
    gold = tk["output_ids"][:n]
    top = tk["top20_per_step"]
    out = m.generate(tk["input_ids"], n)
    mism = next((j for j in range(n) if out[j] != gold[j]), None)
    ok = mism is None
    note = ""
    if mism is not None:
        gap = top[mism][0][1] - top[mism][1][1]
        ok = abs(gap) < 0.05
        note = f"first divergence at {mism}: ours {out[mism]} gold {gold[mism]}, golden rank0-rank1 gap {gap:.4f} nats"
    res.append(dict(name=f"{p}.greedy{n}", ok=bool(ok), first_divergence=mism, note=note, ours=out[:16], gold=gold[:16]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tf", default="p0,p1,p2", help="prompts for teacher-forced per-layer diffs")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--acc", default="p0,p1,p2,p3,p4", help="prompts for accumulated forward (last-64 rows, logits)")
    ap.add_argument("--greedy", default="p0,p1")
    ap.add_argument("--greedy-n", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--no-quant", action="store_true", help="disable MXFP8/NVFP4 activation quantisation (diagnostic)")
    a = ap.parse_args()
    g = Golden(a.goldens)
    m = RefModel(a.model, a.device, mx_act=not a.no_quant, a4=not a.no_quant, kv_fp8=a.kv_fp8, verbose=False)
    layers = list(range(m.L)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    res, extra = [], {}
    t0 = time.time()
    for p in [x for x in a.tf.split(",") if x]:
        teacher_forced(m, g, p, layers, res)
        print(f"teacher-forced {p} done {time.time() - t0:.0f}s", flush=True)
        json.dump(dict(results=res, extra=extra), open(a.out, "w"), indent=1)
    for p in [x for x in a.acc.split(",") if x]:
        accumulated(m, g, p, res, extra)
        print(f"accumulated {p} done {time.time() - t0:.0f}s", flush=True)
        json.dump(dict(results=res, extra=extra), open(a.out, "w"), indent=1)
    for p in [x for x in a.greedy.split(",") if x]:
        greedy(m, g, p, a.greedy_n, res)
        print(f"greedy {p} done {time.time() - t0:.0f}s", flush=True)
        json.dump(dict(results=res, extra=extra), open(a.out, "w"), indent=1)
    bad = [r for r in res if not r["ok"]]
    print(f"TOTAL {len(res)} checks, {len(bad)} failing")
    for r in bad[:60]:
        print("FAIL", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
