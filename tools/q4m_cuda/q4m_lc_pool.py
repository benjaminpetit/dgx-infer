#!/usr/bin/env python3
"""Q4-LC: pool the long-context teacher-forced rows over the prompts (CPU, numpy) and give paired step-bootstrap 95 % intervals of
(ours - vLLM auto) and (vLLM cutlass prefill - vLLM auto) for top-1 and mean KL. Steps within a prompt are autocorrelated, so the
intervals are optimistic (too narrow): they are a bound on what the data can resolve.
usage: q4m_lc_pool.py --prompt NAME=goldendir:autotf.json:cutlasstf.json [--prompt ...] --ours bisect.json[,bisect2.json] --cfg fast --out FILE"""
import argparse
import json
import os

import numpy as np

from q4m_lc_band import metrics


def vllm_rows(g, D):
    out = []
    for j, st in enumerate(D):
        lp = {int(k): v for k, v in st["lp"].items()}
        out.append(metrics(g["top20_per_step"][j], g["output_ids"][j], st["top"][0], lp, min(lp.values()) - 1.0))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", action="append", required=True)
    ap.add_argument("--ours", required=True, help="bisect JSON files (comma); the configuration is picked with --cfg")
    ap.add_argument("--cfg", default="fast")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ours = {}
    for f in a.ours.split(","):
        for cfg, per in json.load(open(f)).items():
            for p, v in per.items():
                ours.setdefault(cfg, {})[p] = np.array(v["raw"])
    rows = {"auto": {}, "cutlass_tf": {}}
    for spec in a.prompt:
        n, rest = spec.split("=")
        gd, fa, fc = rest.split(":")
        g = json.load(open(os.path.join(gd, n, "tokens.json")))
        rows["auto"][n] = vllm_rows(g, json.load(open(fa))[n])
        rows["cutlass_tf"][n] = vllm_rows(g, json.load(open(fc))[n])
    names = [s.split("=")[0] for s in a.prompt]
    rng = np.random.default_rng(0)
    res = {}
    for sname, ps in {"all": names, "ge8k": [p for p in names if p != "l2k"]}.items():
        r = {}
        cat = lambda d: np.concatenate([d[p] for p in ps])  # noqa: E731
        series = [("auto", rows["auto"]), ("cutlass_tf", rows["cutlass_tf"])] + list(ours.items())
        for lab, d in series:
            if all(p in d for p in ps):
                x = cat(d)
                r[lab] = dict(top1=float(x[:, 0].mean()), mean_kl=float(x[:, 2].mean()), mean_abs_dlp=float(x[:, 1].mean()), steps=len(x))
        for lab, d in [(a.cfg, ours[a.cfg]), ("cutlass_tf", rows["cutlass_tf"])]:
            if not all(p in d for p in ps):
                continue
            x, y = cat(d), cat(rows["auto"])
            ds = []
            for _ in range(2000):
                i = rng.integers(0, len(x), len(x))
                ds.append((x[i, 0].mean() - y[i, 0].mean(), x[i, 2].mean() - y[i, 2].mean()))
            ds = np.array(ds)
            r[lab + "_minus_auto"] = dict(top1=float((x[:, 0] - y[:, 0]).mean()), top1_ci=[float(np.percentile(ds[:, 0], 2.5)), float(np.percentile(ds[:, 0], 97.5))],
                                          mean_kl=float((x[:, 2] - y[:, 2]).mean()), kl_ci=[float(np.percentile(ds[:, 1], 2.5)), float(np.percentile(ds[:, 1], 97.5))])
        res[sname] = r
    json.dump(res, open(a.out, "w"), indent=1)
    for s, r in res.items():
        print(s)
        for k, v in r.items():
            print("  %-22s" % k, {kk: (round(vv, 4) if isinstance(vv, float) else vv if isinstance(vv, int) else [round(z, 4) for z in vv]) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
