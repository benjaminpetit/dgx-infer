#!/usr/bin/env python3
"""Teacher-forced next-token noise band (rule of Phase 5f): every configuration is evaluated on the SAME token sequence
(input + the 64 greedy tokens of the reference golden run) and compared with that golden run's own decode-time top-20.
Metrics per step: top-1 agreement, |dlp| of the teacher token, KL(ref||x) over the reference top-20 (both renormalised on those ids).
Configurations: vLLM cutlass / auto (tf_*.json from tf_logprobs.py, prefill path) and the reference (this script, full vocabulary).
usage: q4m_tfband.py --model DIR --golden goldens/q4m/cutlass_a --vllm auto=goldens/q4m/tf_auto.json,cutlass=... --out build/q4m/tfband.json [--kv-fp8]"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_forward import RefModel  # noqa: E402


def metrics(ref_top, ref_tok, x_top, x_lp, x_default):
    """ref_top: [[id, lp]*20] for one step; x_top: argmax id of x; x_lp: dict id -> lp (may be partial)."""
    ids = [int(i) for i, _ in ref_top]
    pc = np.exp(np.array([lp for _, lp in ref_top], dtype=np.float64))
    pc /= pc.sum()
    lx = np.array([x_lp.get(i, x_default) for i in ids], dtype=np.float64)
    px = np.exp(lx)
    px /= px.sum()
    kl = float(np.sum(pc * (np.log(pc) - np.log(px))))
    d_lp = abs(x_lp.get(ref_tok, x_default) - dict((int(i), lp) for i, lp in ref_top)[ref_tok])
    return int(x_top == ids[0]), d_lp, kl


def summarize(per_prompt):
    allm = [m for v in per_prompt.values() for m in v]
    t1 = np.mean([m[0] for m in allm])
    dl = np.array([m[1] for m in allm])
    kl = np.array([m[2] for m in allm])
    return dict(steps=len(allm), top1=float(t1), mean_abs_dlp=float(dl.mean()), p95_abs_dlp=float(np.percentile(dl, 95)),
                mean_kl=float(kl.mean()), p95_kl=float(np.percentile(kl, 95)), max_kl=float(kl.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--vllm", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="p0,p1,p2,p3,p4")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    prompts = a.prompts.split(",")
    gold = {p: json.load(open(os.path.join(a.golden, p, "tokens.json"))) for p in prompts}
    res = {}
    for spec in [s for s in a.vllm.split(",") if s]:
        name, path = spec.split("=")
        d = json.load(open(path))
        per = {}
        for p in prompts:
            if p not in d:
                continue
            ms = []
            for j, st in enumerate(d[p]):
                lp = {int(k): v for k, v in st["lp"].items()}
                ms.append(metrics(gold[p]["top20_per_step"][j], gold[p]["output_ids"][j], st["top"][0], lp, min(lp.values()) - 1.0))
            per[p] = ms
        res[name] = dict(summary=summarize(per), per_prompt={p: summarize({p: v}) for p, v in per.items()})
        print(name, json.dumps(res[name]["summary"]), flush=True)
    m = RefModel(a.model, a.device, kv_fp8=a.kv_fp8)
    per = {}
    for p in prompts:
        g = gold[p]
        ids = torch.tensor(g["input_ids"] + g["output_ids"], dtype=torch.int64)
        L0 = len(g["input_ids"])
        m.reset()
        with torch.no_grad():
            blk, _ = m.forward(ids)
            lg = m.logits_of(blk[L0 - 1:L0 - 1 + len(g["output_ids"])]).float()
            lsm = torch.log_softmax(lg, -1).cpu().numpy()
        ms = []
        for j in range(len(g["output_ids"])):
            top20 = [int(i) for i, _ in g["top20_per_step"][j]]
            lp = {i: float(lsm[j, i]) for i in top20}
            lp[g["output_ids"][j]] = float(lsm[j, g["output_ids"][j]])
            ms.append(metrics(g["top20_per_step"][j], g["output_ids"][j], int(lsm[j].argmax()), lp, -30.0))
        per[p] = ms
        print("ours", p, json.dumps(summarize({p: ms})), flush=True)
    res["ours" + ("_kvfp8" if a.kv_fp8 else "")] = dict(summary=summarize(per), per_prompt={p: summarize({p: v}) for p, v in per.items()})
    print("ours", json.dumps(res["ours" + ("_kvfp8" if a.kv_fp8 else "")]["summary"]))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
