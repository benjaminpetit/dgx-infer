#!/usr/bin/env python3
"""Q8 time to first token of a cold prompt (spec_begin = main fast prefill + drafter prefill + first token + first draft), reference drafter prefill (Q5
path) against the fast drafter prefill, plus the main prefill alone (Engine.prefill, chunks of 8192 and of 1024). Prompts are prefixes of the frozen long
prompt (goldens/q4m/long). tok/s = prompt tokens / seconds. Run it inside the GPU lock window (run_gpu_q7.sh).
usage: q4m_mtp_pf_bench.py --model /model --long /goldens/q4m/long --lens 2048,8192,60416,131008 --max-seq 131136 --reps 3 --out FILE"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--long", default="/goldens/q4m/long")
    ap.add_argument("--src", default="l128k")
    ap.add_argument("--lens", default="2048,8192,60416,131008")
    ap.add_argument("--max-seq", type=int, default=131136)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ref-reps", type=int, default=1, help="repetitions of the (slow) reference drafter prefill")
    ap.add_argument("--modes", default="main8192,main1024,ref,fast")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _dgxi_q4m as q
    src = np.array(json.load(open(os.path.join(a.long, a.src, "tokens.json")))["input_ids"], dtype=np.int64)
    if max(int(x) for x in a.lens.split(",")) > len(src):  # extend with another frozen long prompt (timing only needs tokens)
        src = np.concatenate([src, np.array(json.load(open(os.path.join(a.long, "l64k", "tokens.json")))["input_ids"], dtype=np.int64)])
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    lens = [int(x) for x in a.lens.split(",")]
    modes = a.modes.split(",")
    res = dict(chunk=a.chunk, rows=[])
    # warm-up: kernels, allocations, graphs
    eng.set_mtp_prefill_fast(True)
    eng.spec_begin(src[:2053], 2, 0.0, True, True, 4, [], a.chunk)
    eng.set_mtp_prefill_fast(False)
    eng.spec_begin(src[:2053], 2, 0.0, True, True, 4, [], a.chunk)
    eng.reset()
    eng.prefill(src[:4096], 0, 8192, 1)
    for n in lens:
        ids = np.ascontiguousarray(src[:n])
        for mode in modes:
            reps = a.ref_reps if mode == "ref" else a.reps
            runs = []
            for _ in range(reps):
                if mode.startswith("main"):
                    ch = int(mode[4:])
                    eng.reset()
                    t0 = time.perf_counter()
                    eng.prefill(ids, 0, ch, 1)
                    dt = time.perf_counter() - t0
                    runs.append(dict(secs=dt))
                else:
                    eng.set_mtp_prefill_fast(mode == "fast")
                    t0 = time.perf_counter()
                    eng.spec_begin(ids, 2, 0.0, True, True, 2, [], a.chunk)
                    dt = time.perf_counter() - t0
                    info = eng.mtp_pf_info()
                    runs.append(dict(secs=dt, **info))
            med = sorted(runs, key=lambda r: r["secs"])[len(runs) // 2]
            row = dict(n=n, mode=mode, secs=med["secs"], tok_s=n / med["secs"], runs=[r["secs"] for r in runs])
            if not mode.startswith("main"):
                row["ms_main_host"] = med["ms_main_host"]
                row["ms_mtp"] = med["ms_mtp_gpu"] if mode == "fast" else med["ms_mtp_host"]
            res["rows"].append(row)
            print(json.dumps(row), flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
