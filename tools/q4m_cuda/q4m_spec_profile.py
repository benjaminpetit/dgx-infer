#!/usr/bin/env python3
"""Per-stage GPU time of the Q5 verify pass (T rows), the drafter chain step and the graph replays (graph / graph + PDL), from a real context.
usage: q4m_spec_profile.py --model /model --out FILE [--ctx 128|8192] --T 2,4,8"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", default="2,4,8")
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--max-seq", type=int, default=9728)
    a = ap.parse_args()
    import _dgxi_q4m as q
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    rng = np.random.default_rng(3)
    ids = rng.integers(1000, 100000, size=a.ctx).astype(np.int64)
    eng.spec_begin(ids, 3, 0.0, True, True, 1000, [], 1024)
    res = {}
    for T in [int(x) for x in a.T.split(",")]:
        res[f"verify_T{T}"] = eng.spec_profile(T, 5, False)
        print(f"verify T={T}:", {k: round(v, 3) for k, v in res[f"verify_T{T}"].items()}, flush=True)
    res["chain"] = eng.spec_profile(1, 5, True)
    print("chain:", {k: round(v, 3) for k, v in res["chain"].items()}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
