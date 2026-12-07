#!/usr/bin/env python3
"""S1 analysis (docs/qwen4_dflash_plan.md S1): kill point K1 numbers and gate S1-a on the dumps of s1_window.sh.

Layout read (W = the window's work dir, copied to --root):
    <root>/dumps/tap_<TAP>_k<K>/<case>/r<NNNNNN>.pt     per propose call, written by vllm_patch/q4m_dump.py
    <root>/results/tap_<TAP>_k<K>.json                  s1_driver.py output (texts, /metrics deltas)

Subcommands (torch needed; `k1` and `s1a` read the dumps with mmap):
  k1            tokens per round and per-position acceptance for every config, tap A/B, kill point K1:
                greedy tokens per round at k = 3 with the best tap < 2.45 (unweighted mean over the 6 Strata prompts) -> stop DFlash.
  s1a           gate S1-a on CPU: tools/q4m_dflash/ref_dflash2.py (fp32) fed vLLM's dumped tap rows, positions and anchors, round
                by round with the cumulative drafter context, against vLLM's drafts / candidates / edge rows / final hidden:
                top-16 candidate overlap >= 0.98 and greedy draft agreement >= 98 % (limits fixed before the first measurement;
                the plan's final-hidden rr <= 2e-2 is reported as well).  Needs the drafter checkpoint and the target's
                embedding table + lm_head (extract-head).
  extract-head  copy `model.language_model.embed_tokens.weight` and `lm_head.weight` of the target checkpoint into one small
                safetensors file (run it where the checkpoint is; no GPU).
  all           k1 + s1a.

  python3 s1_analyze.py k1 --root ~/q4m-s1
  python3 s1_analyze.py extract-head --model ~/models/qwen4-35b-a3b-nvfp4-lil --out ~/q4m-s1/embed_head.safetensors
  python3 s1_analyze.py s1a --root ~/q4m-s1 --ckpt ~/models/qwen4-dflash2 --head ~/q4m-s1/embed_head.safetensors --rounds 30
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SIX = ["strata128", "bench128", "chat1", "code2", "strata8k", "l8k"]
PS = ["p0", "p1", "p2", "p3", "p4"]
K1_LIMIT = 2.45
S1A_OVERLAP = 0.98
S1A_AGREE = 0.98
S1A_RR = 2e-2


# ------------------------------------------------------------------------------------------------------------- loading
def config_dirs(root):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "dumps", "tap_*_k*"))):
        m = re.match(r"tap_(.+)_k(\d+)$", os.path.basename(d))
        if m:
            out[(m.group(1), int(m.group(2)))] = d
    return out


def load_streams(cfg_dir, names=None, mmap=True):
    """case -> {req_id: [request dict of every propose call, in order]}.  The warm-up / done cases are skipped."""
    out = {}
    for cd in sorted(glob.glob(os.path.join(cfg_dir, "*"))):
        case = os.path.basename(cd)
        if not os.path.isdir(cd) or case in ("warmup", "done", "nocase") or (names and case not in names):
            continue
        streams: dict = {}
        for f in sorted(glob.glob(os.path.join(cd, "r*.pt"))):
            rec = torch.load(f, map_location="cpu", weights_only=True, mmap=mmap)
            for i, q in enumerate(rec["reqs"]):
                q = dict(q)
                q["_round"] = rec["round"]
                q["_k"] = rec["k"]
                streams.setdefault(q.get("req_id") or f"req{i}", []).append(q)
        out[case] = streams
    return out


# ------------------------------------------------------------------------------------------------------------- K1 numbers
def verified_rounds(stream):
    """[(ndr, accepted, num_sampled)] for every call that verifies the drafts of the previous call.
    Call N receives the verification of call N-1's drafts (module docstring of q4m_dump.py)."""
    rows = []
    for i, q in enumerate(stream):
        if i == 0 or q.get("is_prefill") or int(q["num_sampled"]) <= 0:
            continue
        prev = stream[i - 1]
        ndr = int(q["num_scheduled"]) - 1
        if ndr < 1 or prev.get("draft_tokens") is None:
            continue
        acc = max(0, min(int(q["num_sampled"]) - 1, ndr))
        rows.append((ndr, acc, int(q["num_sampled"])))
    return rows


def stats_of(rows, k):
    n = len(rows)
    if n == 0:
        return dict(rounds=0, tok_per_round=float("nan"), se=float("nan"), per_pos=[float("nan")] * k, cond=[float("nan")] * k, full_k_rounds=0)
    toks = [r[2] for r in rows]
    mean = sum(toks) / n
    sd = math.sqrt(sum((t - mean) ** 2 for t in toks) / max(n - 1, 1))
    per_pos = [sum(1 for r in rows if r[1] >= i) / n for i in range(1, k + 1)]
    cond = []
    for i in range(1, k + 1):
        den = sum(1 for r in rows if r[1] >= i - 1 and r[0] >= i)
        cond.append(sum(1 for r in rows if r[1] >= i) / den if den else float("nan"))
    return dict(rounds=n, tok_per_round=mean, se=sd / math.sqrt(n), per_pos=per_pos, cond=cond,
                full_k_rounds=sum(1 for r in rows if r[0] == k), sum_tok=sum(toks))


def k1_table(root, ks=None):
    res = {}
    for (tap, k), d in config_dirs(root).items():
        if ks and k not in ks:
            continue
        cases = load_streams(d)
        per_case = {}
        for case, streams in cases.items():
            rows = [r for s in streams.values() for r in verified_rounds(s)]
            per_case[case] = stats_of(rows, k)
        metrics = {}
        rj = os.path.join(root, "results", f"tap_{tap}_k{k}.json")
        if os.path.exists(rj):
            for row in json.load(open(rj))["rows"]:
                md = row.get("metrics", {})
                if "error" not in md and md.get("num_drafts"):
                    metrics[row["name"]] = dict(
                        tok_per_round=1 + md["num_accepted_tokens"] / md["num_drafts"],
                        per_pos=[md["per_pos"].get(i, 0.0) / md["num_drafts"] for i in range(k)])
        res[(tap, k)] = dict(per_case=per_case, metrics=metrics)
    return res


def pooled(per_case, names, k):
    sel = [per_case[n] for n in names if n in per_case and per_case[n]["rounds"]]
    rounds = sum(s["rounds"] for s in sel)
    if not rounds:
        return dict(rounds=0, tok_per_round=float("nan"), mean_of_prompts=float("nan"), per_pos=[float("nan")] * k)
    pooled_tok = sum(s["sum_tok"] for s in sel) / rounds
    per_pos = [sum(s["per_pos"][i] * s["rounds"] for s in sel) / rounds for i in range(k)]
    return dict(rounds=rounds, tok_per_round=pooled_tok, mean_of_prompts=sum(s["tok_per_round"] for s in sel) / len(sel), per_pos=per_pos,
                prompts=len(sel))


def report_k1(res, out):
    ks = sorted({k for (_, k) in res})
    out.append("## K1: tokens per round (greedy), per-position acceptance P(accepted >= i)\n")
    best = {}
    for k in ks:
        out.append(f"### k = {k}\n")
        out.append("| tap | set | rounds | tokens / round (mean of prompts) | pooled | per position 1..k |")
        out.append("|---|---|---|---|---|---|")
        for (tap, kk), r in sorted(res.items()):
            if kk != k:
                continue
            for nm, names in (("Strata 6", SIX), ("p0..p4", PS), ("all 11", SIX + PS)):
                p = pooled(r["per_case"], names, k)
                out.append(f"| {tap} | {nm} | {p['rounds']} | {p['mean_of_prompts']:.3f} | {p['tok_per_round']:.3f} | "
                           + " / ".join(f"{x:.3f}" for x in p["per_pos"]) + " |")
            if k == 3:
                best.setdefault("cands", []).append((pooled(r["per_case"], SIX, k)["mean_of_prompts"], tap, r))
        out.append("")
        out.append(f"Per prompt, k = {k} (tokens / round, rounds):\n")
        taps = sorted(t for (t, kk) in res if kk == k)
        out.append("| prompt | " + " | ".join(taps) + " |")
        out.append("|---|" + "---|" * len(taps))
        for n in SIX + PS:
            cells = []
            for t in taps:
                s = res[(t, k)]["per_case"].get(n)
                cells.append(f"{s['tok_per_round']:.2f} +- {s['se']:.2f} ({s['rounds']})" if s and s["rounds"] else "-")
            out.append(f"| {n} | " + " | ".join(cells) + " |")
        out.append("")
        # /metrics cross-check
        taps_m = [t for t in taps if res[(t, k)]["metrics"]]
        if taps_m:
            out.append(f"/metrics cross-check, k = {k} (tokens / round = 1 + accepted / drafts, whole request incl. the last round):\n")
            out.append("| prompt | " + " | ".join(f"{t} metrics / dump" for t in taps_m) + " |")
            out.append("|---|" + "---|" * len(taps_m))
            for n in SIX + PS:
                cells = []
                for t in taps_m:
                    m = res[(t, k)]["metrics"].get(n)
                    s = res[(t, k)]["per_case"].get(n)
                    cells.append(f"{m['tok_per_round']:.3f} / {s['tok_per_round']:.3f}" if m and s and s["rounds"] else "-")
                out.append(f"| {n} | " + " | ".join(cells) + " |")
            out.append("")
    verdict = None
    if best.get("cands"):
        c = sorted(best["cands"], key=lambda x: -x[0] if x[0] == x[0] else 1e9)
        v, tap, _ = c[0]
        ok = v >= K1_LIMIT
        out.append(f"**Kill point K1** (k = 3, unweighted mean over the 6 Strata prompts, limit {K1_LIMIT}): best tap `{tap}` = "
                   f"{v:.3f} tokens / round -> **{'PASS (continue to S2)' if ok else 'KILL (stop DFlash, do only plan section 7)'}**. "
                   + "Other taps: " + ", ".join(f"{t} {x:.3f}" for x, t, _ in c[1:]) + ".\n")
        verdict = dict(best_tap=tap, value=v, limit=K1_LIMIT, passed=ok)
    return verdict


# ------------------------------------------------------------------------------------------------------------- S1-a
class Drafter:
    """ref_dflash2 weights + the target's embedding table and lm_head."""

    def __init__(self, ref, cfg, w, embed, head):
        self.ref, self.cfg, self.w, self.embed, self.head = ref, cfg, w, embed, head
        self.dtype = next(iter(w.values())).dtype  # fp32 (default) or bf16 (--bf16: closer to vLLM's per-op bf16 rounding)

    def embed_rows(self, ids):
        return self.embed[ids.long()].to(self.dtype)


def topk_chunked(ref, cfg, lm_head, hidden_rows, chunk=65536):
    h = hidden_rows.float()
    V = min(cfg.vocab, lm_head.shape[0])
    vals_all, ids_all = [], []
    for lo in range(0, V, chunk):
        hi = min(V, lo + chunk)
        logits = h @ lm_head[lo:hi].float().T
        v, i = torch.topk(logits, min(cfg.sel_top_k, hi - lo), dim=-1)
        vals_all.append(v)
        ids_all.append(i + lo)
    v = torch.cat(vals_all, -1)
    i = torch.cat(ids_all, -1)
    v, j = torch.topk(v, cfg.sel_top_k, dim=-1)
    return torch.gather(i, -1, j).to(torch.int64), v.float() * cfg.output_multiplier


def prune(kv, min_pos):
    for d in kv.d:
        for p in [p for p in d if p < min_pos]:
            del d[p]


def s1a_config(dr: Drafter, streams_by_case, max_rounds, log=print):
    ref, cfg = dr.ref, dr.cfg
    ref.top_k_candidates = lambda c, head, h: topk_chunked(ref, c, head, h)
    tot = dict(rounds=0, steps=0, overlap=0.0, agree=0, agree_steps=0, all_k=0, rr=[], unary_err=[], edge_err=[], edge_n=0, per_pos_agree=None, cases={})
    for case, streams in streams_by_case.items():
        for rid, stream in streams.items():
            usable = [i for i, q in enumerate(stream) if q.get("edges") is not None and q.get("cand_ids") is not None]
            if not usable:
                log(f"  [{case}] no candidate / edge dumps (graph mode?)")
                continue
            if len(usable) > max_rounds:
                step = (len(usable) - 1) / (max_rounds - 1) if max_rounds > 1 else 0
                pick = {usable[min(len(usable) - 1, round(j * step))] for j in range(max_rounds)}
            else:
                pick = set(usable)
            kv = ref.DraftKV(cfg)
            c = dict(rounds=0, overlap=0.0, agree=0, steps=0)
            for i, q in enumerate(stream):
                if q["taps"] is not None and len(q["ctx_pos"]):
                    ref.context_step(cfg, dr.w, kv, q["taps"].to(dr.dtype), q["ctx_pos"].long())
                    prune(kv, int(q["last_valid_pos"]) - cfg.window - 16)
                if i not in pick:
                    continue
                k = len(q["draft_tokens"])
                out = ref.draft_block(cfg, dr.w, kv, dr.embed_rows, dr.head, int(q["last_valid_pos"]), int(q["anchor"]), k)
                vc, vu, ve, vh = q["cand_ids"].long(), q["unary"].float(), q["edges"].float(), q["hidden"].float()
                vd = q["draft_tokens"].long()
                tot["rounds"] += 1
                c["rounds"] += 1
                if tot["per_pos_agree"] is None:
                    tot["per_pos_agree"] = [[0, 0] for _ in range(max(k, 8))]
                for s in range(k):
                    ov = len(set(out["cand"][s].tolist()) & set(vc[s].tolist())) / cfg.sel_top_k
                    tot["overlap"] += ov
                    c["overlap"] += ov
                    a = int(out["tokens"][s] == vd[s])
                    tot["agree"] += a
                    c["agree"] += a
                    tot["steps"] += 1
                    c["steps"] += 1
                    tot["per_pos_agree"][s][0] += a
                    tot["per_pos_agree"][s][1] += 1
                    # unary logits on the common candidates
                    ri = {int(t): j for j, t in enumerate(out["cand"][s].tolist())}
                    for j, t in enumerate(vc[s].tolist()):
                        if t in ri:
                            tot["unary_err"].append(abs(float(out["unary"][s][ri[t]]) - float(vu[s][j])) / max(abs(float(vu[s][j])), 1.0))
                    if torch.equal(out["cand"][s], vc[s]):
                        den = float(ve[s].abs().max())
                        tot["edge_err"].append(float((out["scores"][s] - ve[s]).abs().max()) / max(den, 1e-6))
                        tot["edge_n"] += 1
                if torch.equal(out["tokens"], vd):
                    tot["all_k"] += 1
                hid = out["hidden"][1:]
                tot["rr"].append(float((hid - vh).norm() / vh.norm().clamp_min(1e-12)))
            tot["cases"][case] = dict(rounds=c["rounds"], overlap=c["overlap"] / max(c["steps"], 1), agree=c["agree"] / max(c["steps"], 1))
            log(f"  [{case}] {c['rounds']} rounds: overlap {c['overlap'] / max(c['steps'], 1):.4f} agree {c['agree'] / max(c['steps'], 1):.4f}")
    return tot


def report_s1a(tot, out, label):
    if not tot["steps"]:
        out.append(f"- {label}: no usable rounds")
        return None
    ov = tot["overlap"] / tot["steps"]
    ag = tot["agree"] / tot["steps"]
    rr = sorted(tot["rr"])
    ue = sorted(tot["unary_err"])
    ee = sorted(tot["edge_err"])
    q = lambda a, f: a[min(len(a) - 1, int(f * len(a)))] if a else float("nan")  # noqa: E731
    ok = ov >= S1A_OVERLAP and ag >= S1A_AGREE
    out.append(f"| {label} | {tot['rounds']} | {tot['steps']} | {ov:.4f} | {ag:.4f} | {tot['all_k'] / max(tot['rounds'], 1):.3f} | "
               f"{q(rr, 0.5):.2e} / {q(rr, 0.95):.2e} | {q(ue, 0.5):.1e} / {q(ue, 0.99):.1e} | {q(ee, 0.5):.1e} / {q(ee, 0.99):.1e} | "
               f"{'PASS' if ok else 'FAIL'} |")
    return dict(label=label, rounds=tot["rounds"], steps=tot["steps"], overlap=ov, agree=ag, all_k=tot["all_k"] / max(tot["rounds"], 1),
                rr_median=q(rr, 0.5), rr_p95=q(rr, 0.95), rr_ok=q(rr, 0.95) <= S1A_RR, passed=ok,
                per_pos_agree=[a / b if b else None for a, b in (tot["per_pos_agree"] or [])], cases=tot["cases"])


def load_drafter(ckpt, head_path, bf16=False):
    import ref_dflash2 as ref
    from safetensors import safe_open

    cfg, w = ref.load(ckpt, torch.bfloat16 if bf16 else torch.float32)
    with safe_open(head_path, "pt", device="cpu") as f:
        embed = f.get_tensor("embed_tokens.weight")
        head = f.get_tensor("lm_head.weight")
    return Drafter(ref, cfg, w, embed, head)


def extract_head(model_dir, out_path):
    import json as _json
    from safetensors import safe_open
    from safetensors.torch import save_file

    idx = _json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    names = {"embed_tokens.weight": "model.language_model.embed_tokens.weight", "lm_head.weight": "lm_head.weight"}
    out = {}
    for short, full in names.items():
        with safe_open(os.path.join(model_dir, idx[full]), "pt", device="cpu") as f:
            out[short] = f.get_tensor(full).contiguous()
        print(short, tuple(out[short].shape), out[short].dtype)
    save_file(out, out_path)


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["k1", "s1a", "all", "extract-head"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--ckpt", default=os.path.expanduser("~/models/qwen4-dflash2"))
    ap.add_argument("--head", default="")
    ap.add_argument("--model", default=os.path.expanduser("~/models/qwen4-35b-a3b-nvfp4-lil"))
    ap.add_argument("--out", default="")
    ap.add_argument("--rounds", type=int, default=30, help="S1-a: draft rounds per prompt (evenly spaced) run through the CPU reference")
    ap.add_argument("--k", default="", help="restrict to these k (comma list)")
    ap.add_argument("--json", default="")
    ap.add_argument("--bf16", action="store_true", help="S1-a: reference with bf16 weights / activations (vLLM-like per-op rounding)")
    ap.add_argument("--taps", default="", help="S1-a: only these taps (comma list); default all")
    a = ap.parse_args()
    if a.cmd == "extract-head":
        return extract_head(a.model, a.out)
    ks = {int(x) for x in a.k.split(",")} if a.k else None
    out: list[str] = []
    summary: dict = {}
    if a.cmd in ("k1", "all"):
        res = k1_table(a.root, ks)
        summary["k1"] = report_k1(res, out)
        summary["k1_raw"] = {f"{t}_k{k}": {"per_case": r["per_case"], "metrics": r["metrics"]} for (t, k), r in res.items()}
    if a.cmd in ("s1a", "all"):
        if not a.head:
            raise SystemExit("--head <embed_head.safetensors> is required for s1a (extract-head)")
        t0 = time.time()
        dr = load_drafter(a.ckpt, a.head, a.bf16)
        print(f"drafter + head loaded in {time.time() - t0:.0f} s", flush=True)
        out.append(f"## S1-a: CPU reference ({'bf16' if a.bf16 else 'fp32'}) on vLLM's tap rows vs vLLM's drafts (limits: overlap >= {S1A_OVERLAP}, agreement >= {S1A_AGREE}; "
                   f"final-hidden rr p95 <= {S1A_RR:g} reported)\n")
        out.append("| config | rounds | steps | top-16 overlap | greedy draft agreement | whole block equal | hidden rr median / p95 | unary rel err median / p99 | edge rel err median / p99 | gate |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        s1 = []
        for (tap, k), d in sorted(config_dirs(a.root).items()):
            if (ks and k not in ks) or (a.taps and tap not in a.taps.split(",")):
                continue
            print(f"S1-a {tap} k={k}", flush=True)
            tot = s1a_config(dr, load_streams(d, mmap=True), a.rounds)
            s1.append(report_s1a(tot, out, f"{tap} k={k}"))
        summary["s1a"] = s1
        out.append("")
    text = "\n".join(out)
    print(text)
    if a.json:
        json.dump(summary, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
