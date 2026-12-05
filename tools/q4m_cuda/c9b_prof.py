#!/usr/bin/env python3
"""Q9b: where do the 53 ms of a 4-sequence batched cycle go? Profiling driver for Nsight Systems (cuProfilerStart / Stop around the batched cycles, NVTX range
"cycleN" per cycle; `nsys profile --capture-range=cudaProfilerApi`), engine level (no server): the 4 prompts of stage 0 prefilled into 4 slots (K = 1), a few
warm-up cycles, then `--cycles` profiled batched cycles. Also prints the host wall per cycle (with and without the profiler).
usage (container, cwd /src): python3 tools/q4m_cuda/c9b_prof.py --nseq 4 --cycles 8 --out FILE.json"""
import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
from q4m_spec_bench import STOP, build_prompts  # noqa: E402

try:
    _cu = ctypes.CDLL("libcuda.so.1")
except OSError:
    _cu = None
try:
    import torch
    _nv = torch.cuda.nvtx
except Exception:  # noqa: BLE001
    _nv = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--prompts", default="strata128,bench128,chat1,code2")
    ap.add_argument("--nseq", type=int, default=4)
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--warm", type=int, default=6)
    ap.add_argument("--max-seq", type=int, default=9728)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    eng.slots_init(4, a.max_seq)
    prompts = build_prompts(a.model, a.prompts.split(","))
    names = list(prompts)[:a.nseq]
    for i, n in enumerate(names):
        eng.spec_begin_slot(i, np.array(prompts[n][0], dtype=np.int64), 1, 0.0, True, True, 4096, STOP, 1024)
    slots = list(range(a.nseq))
    for _ in range(a.warm):
        eng.spec_cycle_batch(slots)
    walls = []
    for i in range(a.cycles):  # unprofiled reference
        t0 = time.perf_counter()
        eng.spec_cycle_batch(slots)
        walls.append((time.perf_counter() - t0) * 1000)
    walls_p = []
    if _cu:
        _cu.cuProfilerStart()
    for i in range(a.cycles):
        if _nv:
            _nv.range_push(f"cycle{i}")
        t0 = time.perf_counter()
        eng.spec_cycle_batch(slots)
        walls_p.append((time.perf_counter() - t0) * 1000)
        if _nv:
            _nv.range_pop()
    if _cu:
        _cu.cuProfilerStop()
    res = dict(nseq=a.nseq, wall_ms=[round(x, 2) for x in walls], wall_ms_profiled=[round(x, 2) for x in walls_p])
    print(json.dumps(res), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
