#!/usr/bin/env python3
"""QS gate: one-pass QSA select (DGXI_QSA_ONEPASS) against the T = 1 qsa_select row by row, bitwise on the selection rows and on the attention outputs,
synthetic keys (random / tie-heavy {-1,0,1} / constant), contexts 8K..512K, T = 1..8. Run inside the GPU window (run_gpu_conc.sh).
usage: qs_gate.py --lens 8192,32768,... --json FILE"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _dgxi_q4m as m  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", default="1500,2051,2052,2060,4100,8192,32768,65536,65540,131072,262144,524288")
    ap.add_argument("--json", default="")
    ap.add_argument("--attn-max", type=int, default=262144, help="attention comparison up to this many keys")
    a = ap.parse_args()
    rows = []
    bad = 0
    for N in [int(x) for x in a.lens.split(",")]:
        for mode in (0, 1, 2):
            for T in (1, 2, 3, 4, 5, 6, 7, 8):
                for seed in (1, 2):
                    r = m.qs_onepass_check(N, T, seed, mode, 1 if N <= a.attn_max and seed == 1 else 0)
                    row = dict(N=N, mode=mode, T=T, seed=seed, **r)
                    rows.append(row)
                    exp_valid = 2048 if (N - T + 1) // 4 > 512 else None
                    b = int(r["sel_rows_bad"]) + int(r.get("attn_words_bad", 0))
                    if exp_valid and int(r["sel_valid_min"]) != exp_valid:
                        b += 1  # the rows must be real selections (both paths equal but empty would pass the equality)
                    bad += b
                    if b:
                        print("BAD", json.dumps(row), flush=True)
        print("N", N, "done, bad so far", bad, flush=True)
    print("QS gate: cases", len(rows), "bad", bad, flush=True)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
