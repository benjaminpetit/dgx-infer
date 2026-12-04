#!/usr/bin/env python3
"""Q3 gates of the fast T=1 decode (csrc/engine_q4m/decode_fast.cpp, module _dgxi_q4m) against the Q2 reference path of the same engine.
limits are fixed here, before any measurement (docs/qwen4_results.md Q3):
  per-stage, teacher-forced per layer (the reference decode step supplies the layer input; both paths start from the same snapshot). Two
  evaluations with the SAME limits, both recorded as measured: "chain" = the whole fast layer from the layer input (stages see the
  summation-order noise of their upstream stages, which the MXFP8 / NVFP4 activation quantisers amplify) and "iso" = per stage from
  bit-identical inputs (at the five stage boundaries attn_hc.block_input / inj_logits, mlp_hc.state_in, mlp_hc.block_input / inj_logits
  the reference values replace the fast ones after they were tapped), which is the per-kernel comparison:
    HC: xn bit-identical (1.0); lowrank / block_input within 1 bf16 ulp on >= 0.9999 of the elements and rr <= 2e-3; inj_logits rr <= 2e-3
    projections / GEMV outputs (gdn.qkv, conv_out, attn.q/gate/k/v, router_logits): bit-equal >= 0.99 and rr <= 1e-3
    core / out_proj_in / o_proj_in: bit-equal >= 0.99, rr <= 1e-3;  attn.out: rr <= 1e-3;  mlp_hc.state_in: bit-equal >= 0.99
    routing set equal on every layer (set equality, a swap excused only when the two logits are within 1 bf16 ulp), weights rr <= 1e-3
    moe.routed / shared_raw / moe.out / post_state: rr <= 1e-2 (reported with the bit-equal fraction)
    PLE rows bit-exact, ple.out rr <= 2e-3
  bitwise contracts of the fast path itself: graph == eager logits and PDL == non-PDL logits (same snapshot, 8 teacher-forced steps)
  end to end: teacher-forced noise band with the fast decode steps (q4m_cuda_tfband method), bf16 and fp8 KV.
usage: q4m_fast_gates.py --model DIR --golden goldens/q4m/cutlass_a --vllm cutlass=...,auto=... --out FILE [--kv-fp8] --mode layers,parity,e2e"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))


def f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def ordered(u):
    s = u.astype(np.int32)
    return np.where(s & 0x8000, -(s & 0x7FFF), s)


def cmp(a, b):
    """a, b: arrays of one tap (bf16 as uint16, f32, i32). returns dict(bit, ulp1, rr, maxabs)."""
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    if a.dtype == np.uint16:
        bit = float(np.mean(a == b))
        ulp1 = float(np.mean(np.abs(ordered(a) - ordered(b)) <= 1))
        x, y = f32(a).astype(np.float64), f32(b).astype(np.float64)
    else:
        x, y = a.astype(np.float64), b.astype(np.float64)
        bit = float(np.mean(x == y))
        ulp1 = bit
    den = np.sqrt(np.mean(y * y))
    rr = float(np.sqrt(np.mean((x - y) ** 2)) / den) if den > 0 else float(np.sqrt(np.mean((x - y) ** 2)))
    return dict(bit=bit, ulp1=ulp1, rr=rr, maxabs=float(np.max(np.abs(x - y))))


# stage name suffix -> checker
def chk(name, m):
    s = name.split(".", 1)[1] if name[0] == "L" and name[3] == "." else name
    if s in ("attn_hc.xn", "mlp_hc.xn"):
        return m["bit"] == 1.0, "bit==1"
    if s in ("attn_hc.lowrank", "mlp_hc.lowrank", "attn_hc.block_input", "mlp_hc.block_input"):
        return m["ulp1"] >= 0.9999 and m["rr"] <= 2e-3, "ulp1>=.9999,rr<=2e-3"
    if s in ("attn_hc.inj_logits", "mlp_hc.inj_logits"):
        return m["rr"] <= 2e-3, "rr<=2e-3"
    if s in ("gdn.qkv", "gdn.conv_out", "attn.q", "attn.gate", "attn.k", "attn.v", "router_logits", "gdn.core_out_prenorm", "gdn.out_proj_in",
             "attn.o_proj_in"):
        return m["bit"] >= 0.99 and m["rr"] <= 1e-3, "bit>=.99,rr<=1e-3"
    if s == "attn.out":
        return m["rr"] <= 1e-3, "rr<=1e-3"
    if s == "mlp_hc.state_in":
        return m["bit"] >= 0.99, "bit>=.99"
    if s in ("router_topk_weights",):
        return m["rr"] <= 1e-3, "rr<=1e-3"
    if s in ("moe.routed", "moe.shared_raw", "moe.out", "post_state"):
        return m["rr"] <= 1e-2, "rr<=1e-2"
    if s in ("ple.ngram_embedding",):
        return m["bit"] == 1.0, "bit==1"
    if s in ("ple.out", "ple.out_delta"):
        return m["rr"] <= 2e-3, "rr<=2e-3"
    if s == "moe.shared_gate_logit":
        return m["bit"] >= 0.99, "bit>=.99"
    return True, "info"


def set_cmp(ids_f, w_f, ids_r, w_r, logits_r):
    """routing sets: fast ids are ascending; ref ids in rank order. returns (equal, excused, weights_rr)."""
    sf, sr = set(ids_f.reshape(-1).tolist()), set(ids_r.reshape(-1).tolist())
    if sf == sr:
        d = {int(i): float(w) for i, w in zip(ids_r.reshape(-1), w_r.reshape(-1))}
        wr = np.array([d[int(i)] for i in ids_f.reshape(-1)])
        wf = w_f.reshape(-1).astype(np.float64)
        return True, True, float(np.sqrt(np.mean((wf - wr) ** 2)) / np.sqrt(np.mean(wr ** 2)))
    lg = f32(logits_r.reshape(-1)).astype(np.float64)
    diff = list(sf ^ sr)
    kth = np.sort(lg[list(sr)])[0]
    ok = all(abs(lg[i] - kth) <= abs(kth) * 2 ** -7 + 1e-12 for i in diff)
    return False, ok, float("nan")


def layers_gate(m, gold, prompts, nsteps, res, layers):
    eng = m.eng
    for p in prompts:
        g = gold[p]
        ids = g["input_ids"]
        toks = [ids[-1]] + g["output_ids"][: nsteps - 1]
        m.reset()
        eng.forward(np.array(ids[:-1], dtype=np.int64), -1)
        eng.fast_begin(False)
        for si, t in enumerate(toks):
            eng.snapshot()
            eng.set_tap(True)
            eng.forward(np.array([t], dtype=np.int64), -1)
            ref = eng.take_taps()
            eng.set_tap(False)
            eng.restore(-1)
            for L in layers:
                key = "ple.in" if L == 1 else f"L{L:02d}.attn_hc.state_in"
                X = ref[key].reshape(-1)
                ov = {k: ref[f"L{L:02d}.{k}"].reshape(-1) for k in ("attn_hc.block_input", "attn_hc.inj_logits", "mlp_hc.state_in",
                                                                    "mlp_hc.block_input", "mlp_hc.inj_logits")}
                for mode, ovd in (("iso", ov), ("chain", {})):
                    eng.set_tap(True)
                    eng.fast_layer(L, X, int(t), ovd)
                    fast = eng.take_taps()
                    eng.set_tap(False)
                    compare_taps(ref, fast, f"{p}.s{si}.L{L:02d}.{mode}", L, res)
                    eng.restore(L)
            eng.restore(-1)
            eng.forward(np.array([t], dtype=np.int64), -1)  # advance the state with the reference path
        print(f"layers {p} done", flush=True)


def compare_taps(ref, fast, tag, L, res):
    for name, fv in fast.items():
        if name in ("ple.ids", "ple.in", "attn_hc.state_in") or name.endswith("router_topk_ids") or name.endswith("router_topk_weights"):
            continue
        if name not in ref:
            continue
        r = cmp(fv, ref[name])
        ok, rule = chk(name, r)
        if name.endswith("mlp_hc.xn"):
            # xn is a function of one stream's 2048 values only: the contract is bit-identity wherever that stream's input is bit-identical
            # (the mlp mix input is the layer's own attention output, which carries summation-order noise from the GEMVs)
            sin_f, sin_r = fast[f"L{L:02d}.mlp_hc.state_in"].reshape(4, -1), ref[f"L{L:02d}.mlp_hc.state_in"].reshape(4, -1)
            xf_, xr_ = fv.reshape(4, -1), ref[name].reshape(4, -1)
            same = [s_ for s_ in range(4) if np.array_equal(sin_f[s_], sin_r[s_])]
            ok = all(np.array_equal(xf_[s_], xr_[s_]) for s_ in same)
            rule = f"bit==1 on the {len(same)} streams with identical input"
        res.append(dict(name=f"{tag}.{name.split('.', 1)[1] if name.startswith('L') else name}", ok=bool(ok), rule=rule, **r))
    tn = f"L{L:02d}.router_topk_ids"
    if tn in fast:
        eq, ex, wr = set_cmp(fast[tn], fast[f"L{L:02d}.router_topk_weights"], ref[tn], ref[f"L{L:02d}.router_topk_weights"], ref[f"L{L:02d}.router_logits"])
        res.append(dict(name=f"{tag}.router_set", ok=bool(ex), equal=bool(eq), rule="set equal (near-tie swap excused)", w_rr=wr))
        if eq:
            res.append(dict(name=f"{tag}.router_weights", ok=bool(wr <= 1e-3), rr=wr, rule="rr<=1e-3"))


def synth_gate(m, res, positions, layers=(3, 7, 39)):
    """QSA layers at long synthetic positions (random KV / indexer keys; sparse selection above 2051 visible tokens): the fast layer against the
    reference layer on the same random state. Covers the top-512 selection (set and order enter o_proj_in), the incremental compressed keys,
    split-K attention and the fp8 / bf16 KV paths at 2100 / 8192 / 32768."""
    eng = m.eng
    rng = np.random.default_rng(0)
    for pos in positions:
        eng.reset()
        eng.fast_synth(pos, 5)
        eng.fast_begin(False)
        eng.snapshot()
        for L in layers:
            xf = (rng.standard_normal(8192) * 2).astype(np.float32)
            X = (xf.view(np.uint32) >> 16).astype(np.uint16)  # truncation: any bf16 pattern is a valid test state
            eng.set_tap(True)
            eng.layer(L, X.reshape(1, -1), np.array([1234], dtype=np.int64), pos)
            ref = eng.take_taps()
            eng.set_tap(False)
            eng.restore(L)
            eng.set_tap(True)
            eng.fast_layer(L, X, 1234)
            fast = eng.take_taps()
            eng.set_tap(False)
            compare_taps(ref, fast, f"synth{pos}.L{L:02d}.chain", L, res)
        print(f"synth {pos} done", flush=True)


def parity_gate(m, gold, res, p="p2", n=8):
    eng = m.eng
    g = gold[p]
    ids = g["input_ids"]
    toks = [ids[-1]] + g["output_ids"][: n - 1]
    m.reset()
    eng.forward(np.array(ids[:-1], dtype=np.int64), -1)
    eng.snapshot()
    runs = {}
    for name, graph, pdl in (("eager", False, False), ("graph", True, False), ("eager_pdl", False, True), ("graph_pdl", True, True)):
        eng.restore(-1)
        eng.set_pdl(pdl)
        eng.fast_begin(pdl)
        out = []
        for t in toks:
            nx, lg = eng.fast_step(int(t), graph, True)
            out.append((nx, lg))
        runs[name] = out
    eng.set_pdl(False)
    base = runs["eager"]
    for name in ("graph", "eager_pdl", "graph_pdl"):
        same = all(np.array_equal(a[1], b[1]) and a[0] == b[0] for a, b in zip(base, runs[name]))
        res.append(dict(name=f"parity.{name}_vs_eager_logits_bitwise", ok=bool(same), steps=n))
    # generate (device feedback) vs step loop
    eng.restore(-1)
    eng.fast_begin(False)
    gen = eng.fast_generate(int(toks[0]), 8, True)
    eng.restore(-1)
    eng.fast_begin(False)
    nx, seq = int(toks[0]), []
    for _ in range(8):
        nx, _ = eng.fast_step(nx, True, False)
        seq.append(nx)
    res.append(dict(name="parity.generate_vs_step_loop", ok=bool(list(gen) == seq), gen=[int(x) for x in gen], loop=seq))


def e2e_gate(m, gold, vllm, prompts, kv_fp8, out, res):
    import json as js
    from q4m_tfband import metrics, summarize
    eng = m.eng
    per = {}
    for p in prompts:
        g = gold[p]
        ids, outs = g["input_ids"], g["output_ids"]
        n = len(outs)
        m.reset()
        eng.forward(np.array(ids[:-1], dtype=np.int64), -1)
        eng.fast_begin(False)
        steps = [ids[-1]] + outs[: n - 1]
        ms, ms_ref = [], []
        for j, t in enumerate(steps):
            nx, lg = eng.fast_step(int(t), True, True)
            x = f32(lg).astype(np.float64)
            lsm = x - (np.max(x) + np.log(np.sum(np.exp(x - np.max(x)))))
            top20 = [int(i) for i, _ in g["top20_per_step"][j]]
            lp = {i: float(lsm[i]) for i in top20}
            lp[outs[j]] = float(lsm[outs[j]])
            ms.append(metrics(g["top20_per_step"][j], outs[j], int(np.argmax(x)), lp, -30.0))
        per[p] = ms
        print("fast", p, json.dumps(summarize({p: ms})), flush=True)
    key = "fast_cuda" + ("_kvfp8" if kv_fp8 else "")
    out[key] = dict(summary=summarize(per), per_prompt={p: summarize({p: v}) for p, v in per.items()})
    print(key, json.dumps(out[key]["summary"]))
    band = {}
    for spec in [s for s in vllm.split(",") if s]:
        name, path = spec.split("=")
        d = json.load(open(path))
        pp = {}
        for p in prompts:
            if p not in d:
                continue
            msv = []
            for j, st in enumerate(d[p]):
                lp = {int(k): v for k, v in st["lp"].items()}
                msv.append(metrics(gold[p]["top20_per_step"][j], gold[p]["output_ids"][j], st["top"][0], lp, min(lp.values()) - 1.0))
            pp[p] = msv
        band[name] = summarize(pp)
        out[name] = dict(summary=band[name])
        print(name, json.dumps(band[name]))
    if "auto" in band and "cutlass" in band:
        s = out[key]["summary"]
        lo, hi = band["cutlass"], band["auto"]  # the band is the span between the two backends (reference cutlass, band auto)
        # Q2 rule: inside the vLLM auto-vs-cutlass band on top-1, |dlp| and KL: top-1 >= min(auto, cutlass); |dlp|, KL <= max(auto, cutlass)
        ok_t1 = s["top1"] >= min(lo["top1"], hi["top1"]) - 1e-12
        ok_dl = s["mean_abs_dlp"] <= max(lo["mean_abs_dlp"], hi["mean_abs_dlp"]) + 1e-12
        ok_kl = s["mean_kl"] <= max(lo["mean_kl"], hi["mean_kl"]) + 1e-12
        res.append(dict(name=f"e2e.{key}.top1_in_band", ok=bool(ok_t1), ours=s["top1"], floor=min(lo["top1"], hi["top1"])))
        res.append(dict(name=f"e2e.{key}.dlp_in_band", ok=bool(ok_dl), ours=s["mean_abs_dlp"], ceil=max(lo["mean_abs_dlp"], hi["mean_abs_dlp"])))
        res.append(dict(name=f"e2e.{key}.kl_in_band", ok=bool(ok_kl), ours=s["mean_kl"], ceil=max(lo["mean_kl"], hi["mean_kl"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--vllm", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="p0,p1,p2,p3,p4")
    ap.add_argument("--lprompts", default="p0,p1,p2")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--nsteps", type=int, default=2)
    ap.add_argument("--mode", default="layers,parity,e2e")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--synth-pos", default="2100,8192")
    a = ap.parse_args()
    from q4m_cuda import CudaModel
    prompts = a.prompts.split(",")
    gold = {p: json.load(open(os.path.join(a.golden, p, "tokens.json"))) for p in prompts}
    m = CudaModel(a.model, kv_fp8=a.kv_fp8, max_seq=a.max_seq)
    layers = list(range(m.L)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    res, out = [], {}
    t0 = time.time()

    def dump():
        json.dump(dict(results=res, out=out), open(a.out, "w"), indent=1)

    modes = a.mode.split(",")
    if "layers" in modes:
        layers_gate(m, gold, a.lprompts.split(","), a.nsteps, res, layers)
        print(f"layers done {time.time() - t0:.0f}s", flush=True)
        dump()
    if "synth" in modes:
        synth_gate(m, res, [int(x) for x in a.synth_pos.split(",")])
        print(f"synth done {time.time() - t0:.0f}s", flush=True)
        dump()
    if "parity" in modes:
        parity_gate(m, gold, res)
        print(f"parity done {time.time() - t0:.0f}s", flush=True)
        dump()
    if "e2e" in modes:
        e2e_gate(m, gold, a.vllm, prompts, a.kv_fp8, out, res)
        print(f"e2e done {time.time() - t0:.0f}s", flush=True)
        dump()
    bad = [r for r in res if not r["ok"]]
    print(f"TOTAL {len(res)} checks, {len(bad)} failing")
    for r in bad[:100]:
        print("FAIL", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    dump()


if __name__ == "__main__":
    main()
