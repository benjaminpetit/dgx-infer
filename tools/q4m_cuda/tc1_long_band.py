#!/usr/bin/env python3
"""TC1 long-context teacher-forced DECODE band (phase 8.5 method on qwen4_moe; docs/qwen4_tc_stage1_plan.md step 5).
ours:  fast chunked prefill of input_ids[:-1], then T = 1 fast decode steps teacher-forced on [input_ids[-1]] + output_ids[:-1] of the vLLM
       cutlass DECODE golden (<golden>/<name>/tokens.json: input_ids, output_ids, top20_per_step); per step the full logits row is scored
       against the golden's top-20 (q4m_tfband metrics: top-1, |dlp| of the golden token, KL over the golden top-20). DGXI_TC_ROWS decides TC on / off.
score: the vLLM prefill-TF rows (tf_long_logprobs.py JSON: auto / cutlass) on the same goldens, plus pooled tables with a paired step bootstrap.
usage: tc1_long_band.py ours  --model /model --golden DIR --prompts l24k,... --max-seq 131200 --out FILE
       tc1_long_band.py score --golden DIR --prompts ... --rows name=file[,name=file...] --out FILE      (rows: ours JSONs or vLLM TF JSONs)"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))


def metrics(ref_top, ref_tok, x_top, x_lp, x_default):
    ids = [int(i) for i, _ in ref_top]
    pc = np.exp(np.array([lp for _, lp in ref_top], dtype=np.float64))
    pc /= pc.sum()
    px = np.exp(np.array([x_lp.get(i, x_default) for i in ids], dtype=np.float64))
    px /= px.sum()
    kl = float(np.sum(pc * (np.log(pc) - np.log(px))))
    d_lp = abs(x_lp.get(ref_tok, x_default) - dict((int(i), lp) for i, lp in ref_top)[ref_tok])
    return [int(x_top == ids[0]), d_lp, kl]


def summ(ms):
    a = np.array(ms, dtype=np.float64)
    return dict(steps=len(ms), top1=float(a[:, 0].mean()), mean_abs_dlp=float(a[:, 1].mean()), mean_kl=float(a[:, 2].mean()),
                p95_kl=float(np.percentile(a[:, 2], 95)))


def f32(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def ours(a):
    from q4m_cuda import CudaModel
    m = CudaModel(a.model, kv_fp8=a.kv_fp8, max_seq=a.max_seq, arena_mib=a.arena)
    eng = m.eng
    tc = bool(m.q.tc_rows_on())
    res = dict(tc_rows=tc, per_prompt={}, steps={})
    for p in a.prompts.split(","):
        g = json.load(open(os.path.join(a.golden, p, "tokens.json")))
        ids, outs = g["input_ids"], g["output_ids"]
        n = min(len(outs), a.n)
        t0 = time.time()
        eng.reset()
        pre = np.array(ids[:-1], dtype=np.int64)
        for c0 in range(0, len(pre), a.chunk):
            eng.prefill(pre[c0:c0 + a.chunk], -1, a.chunk, 1)
        eng.fast_begin(False)
        steps = [ids[-1]] + outs[: n - 1]
        ms, toks = [], []
        for j, t in enumerate(steps):
            nx, lg = eng.fast_step(int(t), True, True)
            x = f32(lg).astype(np.float64)
            lsm = x - (np.max(x) + np.log(np.sum(np.exp(x - np.max(x)))))
            top20 = [int(i) for i, _ in g["top20_per_step"][j]]
            lp = {i: float(lsm[i]) for i in top20}
            lp[outs[j]] = float(lsm[outs[j]])
            am = int(np.argmax(x))
            toks.append(am)
            ms.append(metrics(g["top20_per_step"][j], outs[j], am, lp, -30.0))
        res["steps"][p] = ms
        res["per_prompt"][p] = dict(summ(ms), argmax=toks, sec=round(time.time() - t0, 1))
        print("ours", p, "tc" if tc else "old", json.dumps(summ(ms)), f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"))
    res["summary"] = summ([x for v in res["steps"].values() for x in v])
    print("ours pooled", json.dumps(res["summary"]))
    json.dump(res, open(a.out, "w"), indent=1)


def vllm_steps(path, gold, prompts):
    d = json.load(open(path))
    if "steps" in d and "per_prompt" in d:  # an `ours` file
        return {p: d["steps"][p] for p in prompts if p in d["steps"]}
    out = {}
    for p in prompts:
        if p not in d:
            continue
        ms = []
        for j, st in enumerate(d[p]):
            lp = {int(k): v for k, v in st["lp"].items()}
            ms.append(metrics(gold[p]["top20_per_step"][j], gold[p]["output_ids"][j], st["top"][0], lp, min(lp.values()) - 1.0))
        out[p] = ms
    return out


def score(a):
    prompts = a.prompts.split(",")
    gold = {p: json.load(open(os.path.join(a.golden, p, "tokens.json"))) for p in prompts}
    rows = {}
    for spec in a.rows.split(","):
        name, path = spec.split("=")
        rows[name] = vllm_steps(path, gold, prompts)
    res = dict(rows={}, per_prompt={}, pairs={})
    for name, st in rows.items():
        res["rows"][name] = summ([x for p in prompts if p in st for x in st[p][: a.n]])
        res["per_prompt"][name] = {p: summ(st[p][: a.n]) for p in prompts if p in st}
        print(f"{name:12s}", json.dumps(res["rows"][name]))
    # paired step bootstrap of the differences (row - base) on the common steps; optimistic (steps are autocorrelated)
    rng = np.random.default_rng(0)
    names = list(rows)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            cp = [p for p in prompts if p in rows[x] and p in rows[y]]
            A = np.array([s for p in cp for s in rows[x][p][: a.n]], dtype=np.float64)
            B = np.array([s for p in cp for s in rows[y][p][: a.n]], dtype=np.float64)
            m = min(len(A), len(B))
            A, B = A[:m], B[:m]
            D = A - B
            bs = np.array([D[rng.integers(0, m, m)].mean(0) for _ in range(2000)])
            lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
            res["pairs"][f"{x}-{y}"] = dict(steps=m, d_top1=[float(D[:, 0].mean()), float(lo[0]), float(hi[0])],
                                            d_dlp=[float(D[:, 1].mean()), float(lo[1]), float(hi[1])], d_kl=[float(D[:, 2].mean()), float(lo[2]), float(hi[2])])
            print(f"{x} - {y}:", json.dumps(res["pairs"][f"{x}-{y}"]))
    json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ours", "score"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--golden", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--max-seq", type=int, default=131200)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--arena", type=int, default=2048)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--rows", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ours(a) if a.mode == "ours" else score(a)


if __name__ == "__main__":
    main()
