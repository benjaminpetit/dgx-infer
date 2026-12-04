#!/usr/bin/env python3
"""Markdown tables of the Q5 results from build/q4m/q5/*.json (docs/qwen4_results.md Q5). usage: q4m_spec_summary.py [DIR]"""
import json
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "build/q4m/q5"


def load(n):
    p = os.path.join(D, n)
    return json.load(open(p)) if os.path.exists(p) else None


def gate_counts(n):
    r = load(n)
    if r is None:
        return "not run"
    bad = [x for x in r if not x["ok"]]
    return f"{len(r) - len(bad)} / {len(r)}" + (f" (failed: {', '.join(x['name'] for x in bad[:6])})" if bad else "")


print("## gates")
for n in ("rows_bf16.json", "rows_fp8.json", "greedy_bf16.json", "greedy_fp8.json", "samp_a.json", "samp_e2e.json"):
    print(f"- {n}: {gate_counts(n)}")

g = load("greedy_bf16.json")
if g:
    print("\n## greedy identity: tokens / cycle and alpha_1 (bf16 KV, 160 tokens, informational)")
    rows = {}
    for x in g:
        if x["name"].startswith("greedy.") and ".k" in x["name"] and "tok_per_cycle" in x:
            _, p, k, dv, mode = x["name"].split(".")
            rows.setdefault((p, dv), {})[k + "." + mode] = (x["tok_per_cycle"], x["alpha1"], x["ok"])
    for (p, dv), d in sorted(rows.items()):
        print(p, dv, {k: (round(v[0], 2), round(v[1], 2), v[2]) for k, v in sorted(d.items()) if k.endswith("graph")})

for name in ("bench_main", "bench_dv", "bench_fp8", "bench_tau", "bench_a1"):
    b = load(name + ".json")
    if not b:
        continue
    print(f"\n## {name}  (kv_fp8={b.get('kv_fp8')}, n={b['n']}, median of {b['reps']})")
    print("| prompt | P | T=1 tok/s | K | tau | dv | tok/s | x T=1 | tok/cycle | alpha1 | ms/cycle | rows/cycle |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    base = {r["prompt"]: r for r in b["baseline_rows"]}
    for r in b["rows"]:
        bt = base[r["prompt"]]["tok_s"]
        print(f"| {r['prompt']} | {r['P']} | {bt:.1f} | {'auto' if r['k'] <= 0 else r['k']} | {r['tau']} | {r.get('dv', 0)} | {r['tok_s']:.1f} | {r['tok_s'] / bt:.2f} | "
              f"{r['tok_per_cycle']:.2f} | {r['alpha1']:.3f} | {r['ms_per_cycle']:.1f} | {r['rows_per_cycle']:.2f} |")

# vLLM alpha_1 vs ours
v1 = load("vllm_alpha_k1.json")
a1 = load("bench_a1.json")
if v1 and a1:
    print("\n## alpha_1: vLLM (K = 1, /metrics counters) vs ours (K = 1, same prompt ids, greedy, 256 tokens)")
    print("| prompt | vLLM drafts | vLLM accepted | vLLM alpha_1 | ours alpha_1 (full vocab) | ours alpha_1 (draft vocab 65536) | diff full (pp) | diff 65536 (pp) |")
    print("|---|---|---|---|---|---|---|---|")
    ours = {}
    for r in a1["rows"]:
        ours[(r["prompt"], r.get("dv", 0))] = r["alpha1"]
    for nm, row in v1["rows"].items():
        va = row["accepted"] / row["drafts"] if row["drafts"] else float("nan")
        of, o6 = ours.get((nm, 0)), ours.get((nm, 65536))
        d1 = 100 * (of - va) if of is not None else float("nan")
        d2 = 100 * (o6 - va) if o6 is not None else float("nan")
        print(f"| {nm} | {row['drafts']:.0f} | {row['accepted']:.0f} | {va:.3f} | {of if of is None else round(of, 3)} | {o6 if o6 is None else round(o6, 3)} | {d1:+.1f} | {d2:+.1f} |")
    # pooled over the prompts both sides ran (weights = number of drafts of each run): the per-prompt numbers carry ~3 pp of binomial noise
    import math
    def pooled(sel):
        num = den = 0.0
        for nm, row in v1["rows"].items():
            r = ours.get((nm, sel))
            if r is None:
                continue
            den += row["drafts"]
            num += row["drafts"] * r
        return num / den if den else float("nan"), den
    va_all = sum(r["accepted"] for r in v1["rows"].values()) / sum(r["drafts"] for r in v1["rows"].values())
    for sel, nm_ in ((0, "full vocab"), (65536, "draft vocab 65536")):
        o_, n_ = pooled(sel)
        se = math.sqrt(va_all * (1 - va_all) / n_) * 100 if n_ else float("nan")
        print(f"pooled over the prompts ({int(n_)} vLLM drafts): vLLM {va_all:.3f}, ours ({nm_}) {o_:.3f}, diff {100 * (o_ - va_all):+.1f} pp (binomial SE of one side ~{se:.1f} pp)")
for tag in ("k3_idx", "k3_noidx"):
    v = load(f"vllm_alpha_{tag}.json")
    if v:
        print(f"\n## vLLM K = 3 ({tag}): per-position acceptance (accepted at position / drafts)")
        for nm, row in v["rows"].items():
            print(nm, row["per_pos_rate"], "completion", row["completion_tokens"])

for n in ("prof128.json", "prof8k.json"):
    p = load(n)
    if p:
        print(f"\n## profile {n} (ms per pass, eager, PDL off)")
        for k, d in p.items():
            print(k, {a: round(b, 2) for a, b in sorted(d.items(), key=lambda x: -x[1])[:12]})
