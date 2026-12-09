#!/usr/bin/env python3
"""QB HTTP speed: FOUR concurrent long agent turns (q4m_agent_long prompts: system prompt + 14 tools + Read / Grep results of this repository, sampled T 1.0 top_p .95
top_k 20, thinking high) of different lengths (default 23K, 40K, 55K, 77K tokens) started together, aggregate decode tok/s as bench_matrix computes it
(sum(completion - 1) / (max t_last - min t_first)). Rep 0 fills the prefix cache (discarded), the measured reps start with cached prompts so the four decodes overlap.
usage (recipe bench dir, like q4m_agent_long): qb_agent4.py OUT.json --url http://127.0.0.1:8001 --repo /repo --reps 3 [--targets 23,40,55,77]"""
import argparse, json, os, statistics, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4m_agent_long import build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--repo", default="/repo")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--targets", default="23,40,55,77")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--salt", default="qb")
    a = ap.parse_args()
    from common import stream_chat
    targets = [int(x) * 1000 for x in a.targets.split(",")]
    built = [build(a.repo, i, t) for i, t in enumerate(targets)]
    stream_chat(a.url, a.model, [{"role": "user", "content": "Say ok."}], max_tokens=16, temperature=0, enable_thinking=False)
    out = dict(targets=targets, reps=[])
    for rep in range(a.reps + 1):  # rep 0 = cache fill (its four prefills run in parallel, decode not comparable)
        res = [None] * len(built)
        err = []

        def w(i):
            try:
                m, t = built[i]
                m0 = [dict(m[0], content=f"[{a.salt}] " + m[0]["content"])] + m[1:]
                res[i] = stream_chat(a.url, a.model, m0, max_tokens=a.max_tokens, temperature=1.0, top_p=0.95, top_k=20, seed=7000 + rep * 100 + i, tools=t,
                                     tool_choice="auto", reasoning_effort="high", timeout=1800)
            except Exception as e:  # noqa: BLE001
                err.append(f"w{i}: {e}")

        th = [threading.Thread(target=w, args=(i,)) for i in range(len(built))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        if err or any(r is None for r in res):
            raise RuntimeError(f"rep {rep} failed: {err}")
        first = min(r["t_first"] for r in res)
        last = max(r["t_last"] for r in res)
        tot = sum(max(r["completion_tokens"] - 1, 0) for r in res)
        # overlap window of the four decodes: from the last first-token to the first last-token (all four decoding)
        lo = max(r["t_first"] for r in res)
        hi = min(r["t_last"] for r in res)
        ov = None
        if hi > lo:
            # tokens are not timestamped individually: approximate each stream's rate over its own window and sum the rates (the aggregate while all four decode)
            ov = sum(r["decode_tok_s"] for r in res)
        row = dict(rep=rep, agg_tok_s=tot / (last - first) if last > first else 0.0, sum_per_req_tok_s=ov, per_req=[r["decode_tok_s"] for r in res],
                   prompt_tokens=[r["prompt_tokens"] for r in res], cached=[r["cached_tokens"] for r in res], completion=[r["completion_tokens"] for r in res],
                   ttft=[r["ttft_s"] for r in res])
        print(f"[agent4] rep {rep}: agg {row['agg_tok_s']:.1f} tok/s  sum-of-per-request {ov and round(ov, 1)}  per-req {[round(x, 1) for x in row['per_req']]}  "
              f"prompt {row['prompt_tokens']} cached {row['cached']} completion {row['completion']}", flush=True)
        if rep > 0:
            out["reps"].append(row)
        json.dump(out, open(a.out, "w"), indent=1)
    print(f"[agent4] median agg {statistics.median(r['agg_tok_s'] for r in out['reps']):.1f}  median sum-per-req {statistics.median(r['sum_per_req_tok_s'] or 0 for r in out['reps']):.1f}")


if __name__ == "__main__":
    main()
