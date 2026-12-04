#!/usr/bin/env python3
"""Q4-LC: long-context teacher-forced band (CPU only, numpy). Rows are scored with the Q2 / Q4 metrics (q4m_tfband.metrics, copied here so that
no torch is needed) against the vLLM cutlass DECODE top-20 of the continuation, per prompt:
  * vLLM auto prefill-TF, vLLM cutlass prefill-TF (tf_long_logprobs.py), ours (a tfband JSON of q4m_cuda_tfband.py, optional, several allowed);
  * auto vs cutlass directly (top-1 agreement of their argmax, KL over the cutlass top-20, |dlp| of the teacher token) = the backend spread.
usage: q4m_lc_band.py --golden DIR16 --golden64 DIR64 --auto tf_auto_long.json --cutlass tf_cutlass_long.json [--ours name=file.json ...] --out FILE"""
import argparse
import json
import os

import numpy as np


def metrics(ref_top, ref_tok, x_top, x_lp, x_default):
    ids = [int(i) for i, _ in ref_top]
    pc = np.exp(np.array([lp for _, lp in ref_top], dtype=np.float64))
    pc /= pc.sum()
    px = np.exp(np.array([x_lp.get(i, x_default) for i in ids], dtype=np.float64))
    px /= px.sum()
    kl = float(np.sum(pc * (np.log(pc) - np.log(px))))
    d_lp = abs(x_lp.get(ref_tok, x_default) - dict((int(i), lp) for i, lp in ref_top)[ref_tok])
    return int(x_top == ids[0]), d_lp, kl


def summ(ms):
    a = np.array(ms)
    return dict(steps=len(ms), top1=float(a[:, 0].mean()), mean_abs_dlp=float(a[:, 1].mean()), mean_kl=float(a[:, 2].mean()),
                p95_kl=float(np.percentile(a[:, 2], 95)), max_kl=float(a[:, 2].max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", action="append", required=True, help="name=dir (dir/<name>/tokens.json), repeatable")
    ap.add_argument("--auto", required=True)
    ap.add_argument("--cutlass", required=True)
    ap.add_argument("--ours", action="append", default=[], help="label=tfband json (key ours_cuda*), prompt names inside per_prompt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gold = {}
    for s in a.golden:
        n, d = s.split("=")
        gold[n] = json.load(open(os.path.join(d, n, "tokens.json")))
    A = json.load(open(a.auto))
    C = json.load(open(a.cutlass))
    res = {}
    for p, g in gold.items():
        row = {}
        for nm, D in (("vllm_auto_tf", A), ("vllm_cutlass_tf", C)):
            ms = []
            for j, st in enumerate(D[p]):
                lp = {int(k): v for k, v in st["lp"].items()}
                ms.append(metrics(g["top20_per_step"][j], g["output_ids"][j], st["top"][0], lp, min(lp.values()) - 1.0))
            row[nm] = summ(ms)
        # auto vs cutlass prefill-TF: reference = the cutlass-TF top-20 as a "golden"
        ms = []
        agree = 0
        for j in range(len(A[p])):
            ref_top = sorted(((int(k), v) for k, v in C[p][j]["lp"].items()), key=lambda kv: -kv[1])[:20]
            lp = {int(k): v for k, v in A[p][j]["lp"].items()}
            ms.append(metrics(ref_top, g["output_ids"][j], A[p][j]["top"][0], lp, min(lp.values()) - 1.0))
            agree += int(A[p][j]["top"][0] == C[p][j]["top"][0])
        row["auto_vs_cutlass_tf"] = summ(ms)
        row["auto_vs_cutlass_tf"]["argmax_agree"] = agree / len(A[p])
        res[p] = row
    for o in a.ours:
        lab, f = o.split("=")
        d = json.load(open(f))
        for k, v in d.items():
            if k.startswith("ours"):
                for p in gold:
                    if p in v["per_prompt"]:
                        res[p][lab] = v["per_prompt"][p]
    json.dump(res, open(a.out, "w"), indent=1)
    for p, row in res.items():
        print(p)
        for k, v in row.items():
            print("  %-22s" % k, {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()})


if __name__ == "__main__":
    main()
