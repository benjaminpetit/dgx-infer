#!/usr/bin/env python3
"""LX (1M context) synthetic gates, no model weights: G2.2 long select exact against the Q2 reference beyond 262144 (prefill rows and the T = 1
decode / verify kernel) and G3.2 prefill attention against the Q2 reference on the same selection. Run inside run_lx.sh (GPU lock).
usage: q4m_lx_check.py --lens 262144,524288,1048576 --json FILE [--sections sel,attn]"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _dgxi_q4m as m  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", default="262144,524288,1048576")
    ap.add_argument("--sections", default="sel,attn")
    ap.add_argument("--json", default="")
    ap.add_argument("--attn-rows", type=int, default=64)
    a = ap.parse_args()
    out = {"sel": [], "attn": []}
    lens = [int(x) for x in a.lens.split(",")]
    if "sel" in a.sections:
        for N in lens:
            for mode in (0, 1, 2):
                for (T, seed) in ((8, 1), (1, 2), (64, 3)):
                    for pf_min in (513, 4097):
                        r = m.lx_select_check(N, T, seed, mode, pf_min)
                        row = dict(N=N, mode=mode, T=T, seed=seed, pf_min_nb=pf_min, **r)
                        out["sel"].append(row)
                        print("SEL", json.dumps(row), flush=True)
    if "attn" in a.sections:
        for N in lens:
            for seed in (1, 2):
                r = m.lx_attn_check(N, a.attn_rows, seed)
                row = dict(N=N, T=a.attn_rows, seed=seed, **r)
                out["attn"].append(row)
                print("ATTN", json.dumps(row), flush=True)
    bad = sum(r["pf_rows_bad"] + r["dec_rows_bad"] for r in out["sel"])
    print("SEL total bad rows:", bad, "of", sum(2 * r["rows"] for r in out["sel"]), flush=True)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
