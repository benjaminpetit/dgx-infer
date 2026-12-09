#!/usr/bin/env python3
"""QB kernel gate: batched one-pass select (qsa_select_onepass_b, up to 4 sequences with their own contexts / row counts / keys) against the T = 1 qsa_select row by
row, bitwise on the selection rows, and attn_decode_lanes on the one-pass rows against the single-row attention, bitwise on the bf16 outputs. Synthetic keys (random,
tie-heavy {-1,0,1}, constant). Run inside the GPU window.  usage: qb_gate.py [--json FILE]"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _dgxi_q4m as m  # noqa: E402

MIXES = [
    ([2000, 30000, 63000, 130000], [2, 2, 2, 2]),
    ([130000, 2100, 63000, 30000], [2, 2, 2, 2]),
    ([2052, 2060, 4100, 8192], [2, 2, 2, 2]),
    ([65530, 65540, 65600, 1500], [2, 2, 2, 2]),
    ([30000, 130000], [2, 2]),
    ([131072], [2]),
    ([30000, 63000, 130000], [3, 3, 2]),   # K = 2 shapes (3 + 3 + 2 rows)
    ([8192, 32768, 65540, 100000], [1, 3, 2, 2]),
    ([40000, 70000, 130000, 262000], [2, 2, 2, 2]),
    ([5000, 5003, 5006, 5009], [2, 2, 2, 2]),  # near-identical lengths (rows straddling the same blocks)
    ([2051, 2052, 2053, 70000], [2, 2, 1, 3]),
    ([1500, 1600, 1700, 1800], [4, 2, 1, 1]),  # dense rows only
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--attn-max", type=int, default=300000)
    a = ap.parse_args()
    rows, bad = [], 0
    for Ns, Ts in MIXES:
        for pos_mode in (0, 1, 2, 3, 4):  # 0 consecutive; 1 descending; 2 gapped ascending; 3 row 0 the largest (non-monotonic rows within a sequence)
            if pos_mode and (max(Ts) < 3 and pos_mode != 1 or pos_mode == 4 and max(Ts) < 3):
                continue
            for mode in (0, 1, 2):
                for seed in (1, 2, 3):
                    with_attn = 1 if max(Ns) <= a.attn_max and seed == 1 else 0
                    r = m.qb_onepass_check(Ns, Ts, seed, mode, with_attn, pos_mode)
                    b = int(r["sel_rows_bad"]) + int(r.get("attn_words_bad", 0))
                    if int(r["sparse_rows"]) and int(r["sel_valid_min"]) != 2048:
                        b += 1
                    bad += b
                    rows.append(dict(Ns=Ns, Ts=Ts, mode=mode, seed=seed, pos_mode=pos_mode, **r))
                    if b:
                        print("BAD", json.dumps(rows[-1]), flush=True)
        print("mix", Ns, Ts, "done, bad so far", bad, flush=True)
    print("QB kernel gate: cases", len(rows), "bad", bad, flush=True)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
