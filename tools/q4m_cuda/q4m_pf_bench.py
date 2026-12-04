#!/usr/bin/env python3
"""Q4 prefill speed of the fast chunked prefill (csrc/engine_q4m): tok/s at several prompt lengths, per-scope GPU time of one profiled run.
Prompts are prefixes of the frozen qwen4 long prompts (goldens/q4m/long, tools/ref_dump_q4m/make_long_q4m.py). One warm-up prefill, then
--reps timed prefills (wall clock of Engine.prefill including the final mixer and the D2H of the last row). Run it inside run_q4.sh (the
GPU lock is held for the whole run).
usage: q4m_pf_bench.py --model /model --lens 2048,8192,16384,32768 --long goldens/q4m/long --max-seq 32768 --json FILE"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _dgxi_q4m  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--lens", default="2048,8192,16384,32768")
    ap.add_argument("--long", default="goldens/q4m/long")
    ap.add_argument("--src", default="l128k", help="long prompt whose prefixes are used")
    ap.add_argument("--max-seq", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--gdn-prec", type=int, default=1)
    ap.add_argument("--moe-bm", type=int, default=0)
    ap.add_argument("--sel-min-nb", type=int, default=513)
    ap.add_argument("--json", default="")
    ap.add_argument("--no-mtp", action="store_true")
    a = ap.parse_args()
    src = np.array(json.load(open(os.path.join(a.long, a.src, "tokens.json")))["input_ids"], dtype=np.int64)
    eng = _dgxi_q4m.Engine(a.model, ple=True, mtp=not a.no_mtp, max_seq=a.max_seq, kv_fp8=a.kv_fp8, arena_mib=1024)
    eng.pf_configure(gdn_prec=a.gdn_prec, moe_bm=a.moe_bm, sel_min_nb=a.sel_min_nb, profile=False)
    res = dict(chunk=a.chunk, kv_fp8=a.kv_fp8, gdn_prec=a.gdn_prec, moe_bm=a.moe_bm, sel_min_nb=a.sel_min_nb, rows=[])
    lens = [int(x) for x in a.lens.split(",")]
    eng.reset()
    eng.prefill(src[:min(4096, lens[0])], 0, a.chunk, 1)  # warm-up (kernel attributes, allocations)
    for n in lens:
        ids = np.ascontiguousarray(src[:n])
        ts = []
        for _ in range(a.reps):
            eng.reset()
            t0 = time.perf_counter()
            eng.prefill(ids, 0, a.chunk, 1)
            ts.append(time.perf_counter() - t0)
        row = dict(n=n, secs=[round(t, 4) for t in ts], tok_s=[round(n / t, 1) for t in ts], tok_s_median=round(n / float(np.median(ts)), 1))
        if a.profile:
            eng.pf_configure(gdn_prec=a.gdn_prec, moe_bm=a.moe_bm, sel_min_nb=a.sel_min_nb, profile=True)
            eng.pf_profile()
            eng.reset()
            eng.prefill(ids, 0, a.chunk, 1)
            prof = eng.pf_profile()
            row["scopes_ms"] = {k: round(v, 1) for k, v in sorted(prof.items(), key=lambda kv: -kv[1])}
            eng.pf_configure(gdn_prec=a.gdn_prec, moe_bm=a.moe_bm, sel_min_nb=a.sel_min_nb, profile=False)
        res["rows"].append(row)
        print(json.dumps(row), flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
