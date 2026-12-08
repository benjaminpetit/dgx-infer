#!/usr/bin/env python3
"""Fit the auto-K cost model to q4m_mtpk_bench.py fixed-K results (cfg k1..k5): ms_per_cycle = a + b * K per (prompt, mode), pooled by mode, plus the conditional
acceptance per draft position (from the K = 5 runs: alpha_i = acc_i / acc_{i-1}). Model terms (spec.cpp): a = base + lm, b = row + chain + lm,
lm = 4.35 * nd / VOCAB (nd 32768, VOCAB 248320 -> see --lm).
usage: q4m_mtpk_fit.py FIT.json [--lm 0.574]"""
import json
import sys

import numpy as np


def lsq(xs, ys):
    A = np.vstack([np.ones(len(xs)), xs]).T
    (a, b), *_ = np.linalg.lstsq(A, ys, rcond=None)
    r = np.array(ys) - A @ np.array([a, b])
    return a, b, float(np.sqrt((r ** 2).mean()))


def main():
    f = sys.argv[1]
    lm = float(sys.argv[sys.argv.index("--lm") + 1]) if "--lm" in sys.argv else 0.574
    rows = json.load(open(f))["rows"]
    pool = {}
    for key in sorted({(r["prompt"], r["mode"]) for r in rows}):
        rs = [r for r in rows if (r["prompt"], r["mode"]) == key and r["cfg"].startswith("k")]
        ks = [r["k"] for r in rs]
        ms = [r["ms_per_cycle"] for r in rs]
        a, b, rmse = lsq(ks, ms)
        P = rs[0]["P"]
        print(f"{key[0]:10s} P={P:6d} {key[1]:8s} cycle(K) = {a:6.2f} + {b:5.2f} K   (rmse {rmse:.2f})   ms by K: " + " ".join(f"{m:.2f}" for m in ms))
        pool.setdefault(key[1], []).append((P, a, b))
        k5 = [r for r in rs if r["k"] == 5]
        if k5:
            acc = k5[0]["acc_mean"]
            al = [acc[0]] + [acc[i] / acc[i - 1] if acc[i - 1] > 0 else float("nan") for i in range(1, 5)]
            print(f"{'':10s}        conditional alpha_1..5 at K=5: " + " ".join(f"{x:.3f}" for x in al))
    for mode, v in pool.items():
        a = np.mean([x[1] for x in v])
        b = np.mean([x[2] for x in v])
        print(f"pooled {mode:8s}: a = {a:.2f} (base = {a - lm:.2f} with lm {lm}), b = {b:.2f} (row + chain = {b - lm:.2f})")


if __name__ == "__main__":
    main()
