#!/usr/bin/env python3
"""Engine greedy decode vs the Python reference (ref_forward.RefModel) and vs the vLLM golden tokens (information, not a gate: both differ from
vLLM by noise). Reports the first divergence per prompt.
usage: q4m_cuda_greedy.py --model DIR --goldens goldens/q4m/cutlass_a --out FILE [--n 64] [--kv-fp8]"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))
from q4m_cuda import CudaModel  # noqa: E402
from ref_forward import RefModel  # noqa: E402


def first_div(a, b):
    return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="p0,p1,p2,p3,p4")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--fast", action="store_true", help="Q4: run prefill / layers / moe on the fast kernels")
    ap.add_argument("--chunk", type=int, default=8192)
    a = ap.parse_args()
    m = CudaModel(a.model, kv_fp8=a.kv_fp8, fast=a.fast, chunk=a.chunk)
    ref = RefModel(a.model, "cuda", kv_fp8=a.kv_fp8)
    out = {}
    for p in a.prompts.split(","):
        t = json.load(open(os.path.join(a.goldens, p, "tokens.json")))
        ids, gold = t["input_ids"], t["output_ids"][:a.n]
        t0 = time.time()
        e = m.generate(ids, a.n)
        te = time.time() - t0
        t0 = time.time()
        with torch.no_grad():
            r = ref.generate(ids, a.n)
        tr = time.time() - t0
        row = dict(engine_vs_ref=first_div(e, r), engine_vs_vllm=first_div(e, gold), ref_vs_vllm=first_div(r, gold), n=a.n,
                   engine_s=round(te, 1), ref_s=round(tr, 1), engine=e, ref=r, vllm=gold)
        out[p] = row
        print(p, {k: v for k, v in row.items() if k not in ("engine", "ref", "vllm")}, flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
