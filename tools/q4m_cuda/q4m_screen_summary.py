#!/usr/bin/env python3
"""Certified screening lm_head study: tables from q4m_screen_analyze.py's JSON (candidate-set distributions, timing model).
usage: python3 tools/q4m_cuda/q4m_screen_summary.py build/screen/analysis.json > build/screen/summary.md"""
import json
import sys

import numpy as np

VARIANTS = ["elem", "a16", "blkmax", "rowmax", "ideal", "i8", "i8p2", "i8ideal"]
POL = [("greedy", "greedy"), ("topk20", "T1 top_k 20 (+top_p 0.95)"), ("topp_T0.7", "T0.7 top_p 0.9 (no top_k)"), ("topp_T1", "T1 top_p 0.95 (no top_k)"),
       ("minp0.05_T1", "T1 min_p 0.05 only"), ("untrunc_T1", "T1 untruncated"), ("untrunc_T0.7", "T0.7 untruncated")]
# timing model (ms, GB/s); docs/qwen4_profile2.md: lm_head 4.41 - 4.48 ms at every T (231 GB/s)
T_FULL = 4.44
B = 231.0
SCREEN_MB = 508.6 + 15.9
EXTRA_MB = dict(blkmax=15.9, i8=15.9)  # i8: bf16 scales (31.8 MB) instead of ue8m0 (15.9)
EFF = {1: 1.0, 4: 0.97, 8: 0.88}   # MXFP8 multi-row GEMV efficiency (profile2: T = 4 MXFP8 GEMVs 90 - 95 %, T = 8 81 - 90 %)
GATHER_GBS = 150.0                  # 4 KB contiguous rows gathered by candidate list (estimate)
FIXED = 0.045                       # select / compaction (V x T bf16 hi/lo re-read) + 3 extra launches with PDL
CAP = 4096


def stat(a):
    a = np.asarray(a)
    if a.size == 0:
        return "-"
    return f"{np.median(a):.0f} / {np.percentile(a, 90):.0f} / {np.percentile(a, 99):.0f} / {a.max():.0f}"


def model_ms(c_rows, vn, T):
    """lm_head time of one launch over the rows c_rows (candidate counts) of a verify / decode step"""
    t = (SCREEN_MB + EXTRA_MB.get(vn, 0.0)) / B / EFF[T] + FIXED
    if max(c_rows) > CAP:
        return t + T_FULL  # flagged: the full BF16 GEMV runs too (all rows), bitwise today's
    return t + sum(c_rows) * 4096 / (GATHER_GBS * 1e6)


def main():
    d = json.load(open(sys.argv[1]))
    rows = d["rows"]
    print(f"rows: {len(rows)} ({sum(r['src'] == 'decode' for r in rows)} decode, {sum(r['src'] == 'tf' for r in rows)} teacher-forced)")
    print(f"emulation of the kernel order: {d.get('emul')}")
    print(f"bound violations (must be 0): {d['violations']}")
    print(f"max |ref - Q| / E: " + ", ".join(f"{k} {v:.3f}" for k, v in d["max_err_over_E"].items()))
    oks = {vn: sum(not r[vn]["ok"] for r in rows) for vn in VARIANTS}
    print(f"policy checks failed (must be 0): {oks}")
    print()
    print("### Bound size E (logits), median over rows of the per-row median / max")
    print("| variant | E median | E max (per row, median over rows) | E max overall |")
    print("|---|---|---|---|")
    for vn in VARIANTS:
        em = [r[vn]["E_med"] for r in rows]
        ex = [r[vn]["E_max"] for r in rows]
        print(f"| {vn} | {np.median(em):.3f} | {np.median(ex):.3f} | {max(ex):.3f} |")
    print()
    cats = ["agent", "think", "code", "chat", "long"]
    for vn in VARIANTS:
        print(f"### Candidate-set size |H| per row, variant `{vn}` (median / p90 / p99 / max; all rows)")
        print("| policy | all | " + " | ".join(cats) + " | teacher-forced | rows > 4096 |")
        print("|---|---|" + "---|" * len(cats) + "---|---|")
        for k, name in POL:
            a = [r[vn][k] for r in rows]
            line = f"| {name} | {stat(a)} | " + " | ".join(stat([r[vn][k] for r in rows if r['cat'] == c and r['src'] == 'decode']) for c in cats)
            line += f" | {stat([r[vn][k] for r in rows if r['src'] == 'tf'])} | {100.0 * np.mean(np.array(a) > CAP):.2f} % |"
            print(line)
        print()
    print("### Oracle sizes (exact values; what an exact bound would need) and nucleus sizes")
    print("| quantity | median / p90 / p99 / max |")
    print("|---|---|")
    for k in ("ties_at_max", "oracle_w>0_T1", "oracle_w>0_T0.7", "nucleus_T1_p0.95", "nucleus_T0.7_p0.9"):
        a = [r[k] for r in rows if k in r]
        print(f"| {k} | {stat(a)} |")
    print(f"rows whose maximum is tied (>= 2 tokens at the max bf16 value): {100.0 * np.mean([r['ties_at_max'] > 1 for r in rows]):.2f} %")
    print()
    # timing: groups of T consecutive decode records of one prompt (stand-in for the verify rows of a cycle)
    dec = [r for r in rows if r["src"] == "decode"]
    print("### Estimated lm_head time per launch (ms; today 4.44): mean over groups of T consecutive decode rows; fallback = any row over the cap")
    print("| variant | policy | T = 1 | T = 4 | T = 8 | fallback launches T = 1 / 4 / 8 |")
    print("|---|---|---|---|---|---|")
    for vn in ("elem", "a16", "i8", "i8p2"):
        for k, name in POL[:4] + POL[5:6]:
            res, fb = [], []
            for T in (1, 4, 8):
                ts, fs = [], []
                i = 0
                while i + T <= len(dec):
                    g = dec[i:i + T]
                    if len({r["prompt"] for r in g}) == 1:
                        c = [r[vn][k] for r in g]
                        ts.append(model_ms(c, vn, T))
                        fs.append(max(c) > CAP)
                    i += T
                res.append(np.mean(ts))
                fb.append(100.0 * np.mean(fs))
            print(f"| {vn} | {name} | {res[0]:.2f} | {res[1]:.2f} | {res[2]:.2f} | {fb[0]:.1f} / {fb[1]:.1f} / {fb[2]:.1f} % |")
    print()


if __name__ == "__main__":
    main()
