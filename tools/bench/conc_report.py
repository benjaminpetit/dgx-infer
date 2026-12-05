#!/usr/bin/env python3
"""Markdown tables from the conc_bench.py result files:  conc_report.py results/*.json"""
import json
import sys


def f(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


rows = []
for p in sys.argv[1:]:
    d = json.load(open(p))
    for r in d["runs"]:
        s = r["summary"]
        rows.append((d["label"], s["temperature"], s["concurrency"], s))
print("| config | T | N | reqs ok | out tok | agg tok/s (wall) | agg tok/s (steady) | per-user decode tok/s (mean) | TTFT p50 / p95 s | TTFT short p50 / p95 | TTFT long p50 / p95 (n) | latency p50 / p95 s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for lab, t, n, s in rows:
    print(f"| {lab} | {t:g} | {n} | {s['n_ok']}/{s['n_requests']} | {s['completion_tokens']} | {f(s['agg_tok_s_wall'])} | {f(s['agg_tok_s_steady'])} | "
          f"{f(s['per_user_decode_tok_s_mean'])} | {f(s['ttft_p50'], 2)} / {f(s['ttft_p95'], 2)} | {f(s['ttft_short_p50'], 2)} / {f(s['ttft_short_p95'], 2)} | "
          f"{f(s['ttft_long_p50'], 2)} / {f(s['ttft_long_p95'], 2)} ({s['n_long']}) | {f(s['latency_p50'])} / {f(s['latency_p95'])} |")
