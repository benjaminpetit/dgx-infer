#!/usr/bin/env python3
"""Baseline benchmark for an OpenAI-compatible endpoint (vLLM behind LiteLLM or direct).

Measures, per prompt length: TTFT, prefill tok/s (prompt_tokens / TTFT) and decode tok/s.
stdlib only, so it runs on any node or laptop.

  python3 bench/bench.py --base-url http://llm.lab.foogitiff.fr:8000/v1 \
      --model glm53-flash --label baseline

Results go to bench/results/<label>-<timestamp>.json. Compare two runs with --compare A.json B.json.
Note: for reasoning models the first streamed token may be `reasoning_content`; both count.

Concurrency > 1: per-request prefill_tps/decode_tps include queueing behind other requests, so only TTFT and
e2e_tps (completion tokens / wall time, prefill included) are meaningful there. Use concurrency 1 for rates.
"""
import argparse
import json
import os
import random
import statistics
import string
import sys
import threading
import time
import urllib.request

WORDS = ("the of and to in is that for it as with was on be by at this from or have an are not "
         "but they which one you had all were her would there their what so up out if about who").split()


def make_prompt(approx_tokens: int) -> str:
    # unique nonce first so prefix caching can't flatter the numbers
    nonce = "".join(random.choices(string.ascii_lowercase, k=12))
    body = " ".join(random.choices(WORDS, k=approx_tokens))
    return f"[{nonce}] Summarize the following text in two sentences.\n\n{body}"


def one_request(base_url, model, prompt, max_tokens, api_key):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage = None
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    n_chunks += 1
                    if t_first is None:
                        t_first = time.perf_counter()
    t_end = time.perf_counter()
    if t_first is None or usage is None:
        raise RuntimeError("no tokens or no usage in stream")
    comp = usage["completion_tokens"]
    prompt_tokens = usage["prompt_tokens"]
    ttft = t_first - t0
    decode_time = max(t_end - t_first, 1e-9)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp,
        "ttft_s": ttft,
        "prefill_tps": prompt_tokens / ttft if ttft > 0 else None,
        # the first token is produced at t_first, so decode covers comp-1 tokens
        "decode_tps": (comp - 1) / decode_time if comp > 1 else None,
        "total_s": t_end - t0,
    }


def run_level(args, prompt_tokens, concurrency):
    results, errors = [], []

    def worker():
        try:
            results.append(one_request(args.base_url, args.model, make_prompt(prompt_tokens),
                                       args.max_tokens, args.api_key))
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    summary = []
    for rep in range(args.repeats):
        results.clear()
        threads = [threading.Thread(target=worker) for _ in range(concurrency)]
        t0 = time.perf_counter()
        [t.start() for t in threads]
        [t.join() for t in threads]
        wall = time.perf_counter() - t0
        if results:
            summary.append({
                "rep": rep,
                "wall_s": wall,
                "e2e_tps": sum(r["completion_tokens"] for r in results) / wall,
                "requests": list(results),
            })
    return summary, errors


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _get(level, metric):
    m = level["median"]
    if metric == "e2e_tps":  # results from before the rename call it agg_decode_tps
        return m.get("e2e_tps") or m.get("agg_decode_tps")
    return m.get(metric)


def compare(a_path, b_path):
    a, b = json.load(open(a_path)), json.load(open(b_path))
    print(f"{'prompt':>8} {'conc':>4} | {'metric':<12} {a['label']:>12} {b['label']:>12} {'delta':>8}")
    for la in a["levels"]:
        lb = next((x for x in b["levels"]
                   if x["prompt_tokens"] == la["prompt_tokens"] and x["concurrency"] == la["concurrency"]), None)
        if not lb:
            continue
        # at concurrency > 1 the per-request rates include queueing: compare TTFT and e2e throughput only
        metrics = ("ttft_s", "prefill_tps", "decode_tps") if la["concurrency"] == 1 else ("ttft_s", "e2e_tps")
        for m in metrics:
            va, vb = _get(la, m), _get(lb, m)
            if va and vb:
                print(f"{la['prompt_tokens']:>8} {la['concurrency']:>4} | {m:<12} {va:>12.2f} {vb:>12.2f} {100*(vb/va-1):>+7.1f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default=os.environ.get("BENCH_BASE_URL", "http://localhost:8000/v1"))
    p.add_argument("--model", default=os.environ.get("BENCH_MODEL"))
    p.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", "none"))
    p.add_argument("--label", default="run")
    p.add_argument("--prompt-tokens", type=int, nargs="+", default=[128, 10000, 30000])
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "results"))
    p.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    args = p.parse_args()

    if args.compare:
        return compare(*args.compare)
    if not args.model:
        p.error("--model (or BENCH_MODEL) is required")

    out = {"label": args.label, "model": args.model, "base_url": args.base_url,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "levels": []}
    print("warmup...", file=sys.stderr)
    one_request(args.base_url, args.model, make_prompt(64), 16, args.api_key)

    for pt in args.prompt_tokens:
        for c in args.concurrency:
            summary, errors = run_level(args, pt, c)
            reqs = [r for s in summary for r in s["requests"]]
            level = {
                "prompt_tokens": pt, "concurrency": c, "errors": errors, "runs": summary,
                "median": {
                    "ttft_s": med([r["ttft_s"] for r in reqs]),
                    "prefill_tps": med([r["prefill_tps"] for r in reqs]),
                    "decode_tps": med([r["decode_tps"] for r in reqs]),
                    "e2e_tps": med([s["e2e_tps"] for s in summary]),
                },
            }
            out["levels"].append(level)
            m = level["median"]
            print(f"prompt~{pt:>6} conc={c}: ttft={m['ttft_s']}  prefill={m['prefill_tps']}  "
                  f"decode={m['decode_tps']}  e2e={m['e2e_tps']}  errors={len(errors)}", file=sys.stderr)

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.label}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(path)


if __name__ == "__main__":
    main()
