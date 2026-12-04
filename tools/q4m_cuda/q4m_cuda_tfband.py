#!/usr/bin/env python3
"""Q2 teacher-forced noise band of the CUDA engine (same rule and metrics as tools/q4m_ref/q4m_tfband.py, Phase 5f): every configuration scores
the SAME tokens (input + the 64 greedy tokens of the reference golden run) and is compared with that run's decode-time top-20.
Rows: vLLM cutlass / auto (tf_*.json, the band), our CUDA engine. Engine KV: bf16 (reference = cutlass_a) or fp8 with the checkpoint scales
(--kv-fp8, reference = fp8kv_cutlass). usage: q4m_cuda_tfband.py --model DIR --golden goldens/q4m/cutlass_a --vllm auto=...,cutlass=... --out FILE [--kv-fp8]"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))
from q4m_cuda import CudaModel  # noqa: E402
from q4m_tfband import metrics, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--vllm", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="p0,p1,p2,p3,p4")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--fast", action="store_true", help="Q4: run prefill / layers / moe on the fast kernels")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--moe-mode", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=8192)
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
    m = CudaModel(a.model, kv_fp8=a.kv_fp8, fast=a.fast, chunk=a.chunk, moe_mode=a.moe_mode, max_seq=a.max_seq)
    per = {}
    for p in prompts:
        g = gold[p]
        ids = torch.tensor(g["input_ids"] + g["output_ids"], dtype=torch.int64)
        L0 = len(g["input_ids"])
        n = len(g["output_ids"])
        m.reset()
        if a.fast:  # only the n + 1 last rows are needed (long prompts do not fit one chunk): rows L0 - 1 .. L0 + n - 1
            h, _ = m.eng.prefill(ids.numpy(), 0, a.chunk, n + 1)
            assert h.shape[0] == n + 1, "tail rows != n + 1: choose a chunk whose last chunk has >= n + 1 rows"
            blk = torch.from_numpy(h.view("int16")).view(torch.bfloat16).to(m.dev)
            lsm = torch.log_softmax(m.logits_of(blk[:n]).float(), -1).cpu().numpy()
        else:
            blk, _ = m.forward(ids)
            lsm = torch.log_softmax(m.logits_of(blk[L0 - 1:L0 - 1 + n]).float(), -1).cpu().numpy()
        ms = []
        for j in range(n):
            top20 = [int(i) for i, _ in g["top20_per_step"][j]]
            lp = {i: float(lsm[j, i]) for i in top20}
            lp[g["output_ids"][j]] = float(lsm[j, g["output_ids"][j]])
            ms.append(metrics(g["top20_per_step"][j], g["output_ids"][j], int(lsm[j].argmax()), lp, -30.0))
        per[p] = ms
        print("ours", p, json.dumps(summarize({p: ms})), flush=True)
    k = "ours_cuda" + ("_kvfp8" if a.kv_fp8 else "")
    res[k] = dict(summary=summarize(per), per_prompt={p: summarize({p: v}) for p, v in per.items()})
    print(k, json.dumps(res[k]["summary"]))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
