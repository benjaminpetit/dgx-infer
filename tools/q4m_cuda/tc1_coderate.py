#!/usr/bin/env python3
"""TC1: pass rate of the recipe gate's 4 code tasks under SAMPLED decoding (the gate's sampled settings: temperature 1.0, top_p 0.95, top_k 20,
thinking high, max_tokens 4096), N seeds per task, 4 requests in flight. The gate runs these tasks once, greedy; a single greedy flip cannot tell a
numerics change from noise, the pass rate over seeds can. Uses the frozen gate's own prompts, code extraction and test runner (imported from /bench).
usage (in the dgxi:q4m container with /bench mounted): tc1_coderate.py OUT.json --url http://127.0.0.1:8001 --n 16"""
import argparse
import concurrent.futures as cf
import json
import sys

sys.path.insert(0, "/bench")
import gate_quality as gq  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--url", default=gq.DEFAULT_URL)
    ap.add_argument("--model", default=gq.DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--par", type=int, default=4)
    a = ap.parse_args()
    jobs = [(t, s) for t in gq.CODE_TASKS for s in range(a.n)]

    def one(job):
        task, seed = job
        r = gq.stream_chat(a.url, a.model, [{"role": "user", "content": task["prompt"]}], max_tokens=4096, reasoning_effort="high",
                           temperature=1.0, top_p=0.95, top_k=20, seed=7000 + seed)
        frac, detail = gq.run_code_tests(gq.extract_python_code(r["content"]), task["tests"])
        return dict(id=task["id"], seed=seed, score=frac, ok=frac == 1.0, finish=r.get("finish_reason"), tokens=r.get("completion_tokens"))

    rows = []
    with cf.ThreadPoolExecutor(a.par) as ex:
        for row in ex.map(one, jobs):
            rows.append(row)
            print(json.dumps(row), flush=True)
    summ = {}
    for t in gq.CODE_TASKS:
        rr = [r for r in rows if r["id"] == t["id"]]
        summ[t["id"]] = dict(n=len(rr), pass_rate=sum(r["ok"] for r in rr) / len(rr), mean_score=sum(r["score"] for r in rr) / len(rr))
    print(json.dumps(summ, indent=1))
    json.dump(dict(rows=rows, summary=summ), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
