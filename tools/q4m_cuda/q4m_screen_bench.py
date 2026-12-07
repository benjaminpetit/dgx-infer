#!/usr/bin/env python3
"""SH2: lm_head launch-sequence time per T (full GEMV + argmax vs screened pipeline + argmax, CUDA graphs, PDL), real hidden rows of build/screen/decode.bin.
usage (GPU window, DGXI_SCREEN_HEAD=1): q4m_screen_bench.py --model /model --data build/screen --out FILE"""
import argparse
import json
import os
import sys

import numpy as np

H, V = 2048, 248320


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--data", default="build/screen")
    ap.add_argument("--out", default="build/sh2_bench.json")
    ap.add_argument("--groups", type=int, default=12)
    a = ap.parse_args()
    import _dgxi_q4m as q
    eng = q.Engine(a.model, max_seq=2048, arena_mib=2048)
    assert eng.screen_ready()
    eng.set_pdl(True)
    mm = np.memmap(os.path.join(a.data, "decode.bin"), dtype=np.uint16, mode="r").reshape(-1, H + V)
    rng = np.random.default_rng(3)
    res = {}
    for T in range(1, 9):
        fu, su, fb = [], [], 0
        for g in range(a.groups):
            i0 = int(rng.integers(0, mm.shape[0] - 8))
            r = eng.screen_bench(np.ascontiguousarray(mm[i0:i0 + T, :H]), 200)
            fu.append(r["full_us"])
            su.append(r["scr_us"])
            fb += int(r["fallback"])
        res[T] = dict(full_us=float(np.median(fu)), scr_us=float(np.median(su)), fallbacks=fb)
        print(f"T={T}: full {np.median(fu):.1f} us, screened {np.median(su):.1f} us (fallback groups {fb}/{a.groups})", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
