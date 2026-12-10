#!/usr/bin/env python3
"""BR HTTP speed clients (docs/qwen4_results.md "BR"): N concurrent requests / agent loops against the server on --base, aggregate decode throughput. Host python3, stdlib only
(imports q4m_agent_long / pld_edit_tasks of this repo and `common` of ~/q4m-recipe-bench/bench).

  agent  --c N   N concurrent sampled long agent turns (q4m_agent_long prompts, thinking on, tools), N distinct prompts at a time, --rounds rounds of N prompts.
  edit   --c N   N workers run disjoint slices of the edit-heavy task set (pld_edit_tasks agent loops, sampled, thinking off / on) until --budget-s.
Aggregate decode tok/s = tokens decoded while at least 2 requests were decoding / that time (the requests' decode intervals [first token, last token], uniform rate inside), reported
next to total completion tokens / wall seconds and the mean per-request decode rate. The A/B arm is switched by the driver (br_ab.sh) through the DGXI_BATCH_ROWS_FILE mode file.
usage: br_http.py agent|edit --base URL --repo DIR --c N --out FILE [--salt S] [--rounds R] [--budget-s S]"""
import argparse
import json
import os
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_dflash"))
sys.path.insert(0, os.path.expanduser("~/q4m-recipe-bench/bench"))


def agg_from_intervals(iv):
    """iv: list of (t_first, t_last, tokens). Returns tokens decoded while >= 2 requests decode / that time, and the time at 1 / 2 / 3 / 4 decoding."""
    ev = sorted([(a, 1, i) for i, (a, b, n) in enumerate(iv)] + [(b, -1, i) for i, (a, b, n) in enumerate(iv)])
    act = set()
    tok2 = t2 = 0.0
    tk = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    prev = None
    for t, d, i in ev:
        if prev is not None and t > prev and act:
            dt = t - prev
            k = len(act)
            tk[min(k, 4)] += dt
            if k >= 2:
                t2 += dt
                tok2 += sum(iv[j][2] / max(iv[j][1] - iv[j][0], 1e-6) * dt for j in act)
        if d > 0:
            act.add(i)
        else:
            act.discard(i)
        prev = t
    return (tok2 / t2 if t2 > 0 else 0.0), tk


def do_agent(a):
    import q4m_agent_long as ag
    from common import stream_chat
    targets = [int(x) * 1000 for x in a.targets.split(",")]
    built = [ag.build(a.repo, i, t) for i, t in enumerate(targets)]
    stream_chat(a.base, a.model, [{"role": "user", "content": "Say ok."}], max_tokens=16, temperature=0, enable_thinking=False)
    rows, iv = [], []
    lock = threading.Lock()
    t_begin = time.perf_counter()

    def worker(w):
        for rnd in range(a.rounds):
            i = (rnd * a.c + w) % len(built)
            m, t = built[i]
            m0 = [dict(m[0], content=f"[{a.salt}-{rnd}-{w}] " + m[0]["content"])] + m[1:]  # a distinct prefix per request: no prefix-cache sharing between arms / passes
            r = stream_chat(a.base, a.model, m0, max_tokens=a.max_tokens, temperature=1.0, top_p=0.95, top_k=20, seed=5000 + rnd * 100 + i, tools=t, tool_choice="auto",
                            reasoning_effort="high")
            with lock:
                rows.append(dict(worker=w, round=rnd, prompt=i, prompt_tokens=r["prompt_tokens"], cached=r["cached_tokens"], completion=r["completion_tokens"],
                                 decode_tok_s=r["decode_tok_s"], ttft_s=r["ttft_s"], finish=r["finish_reason"], t_first=r["t_first"], t_last=r["t_last"]))
                if r["t_first"] and r["t_last"] and r["completion_tokens"] > 1:
                    iv.append((r["t_first"], r["t_last"], r["completion_tokens"] - 1))
            print(f"[agent c{a.c}] w{w} r{rnd} p{i} {r['prompt_tokens']} tok: decode {r['decode_tok_s']:.1f} tok/s completion {r['completion_tokens']}", flush=True)

    th = [threading.Thread(target=worker, args=(w,)) for w in range(a.c)]
    [t.start() for t in th]
    [t.join() for t in th]
    wall = time.perf_counter() - t_begin
    agg, tk = agg_from_intervals(iv)
    ds = [r["decode_tok_s"] for r in rows if r["decode_tok_s"] > 0]
    res = dict(kind="agent", c=a.c, salt=a.salt, wall_s=wall, agg_overlap_tok_s=agg, time_at_k=tk, mean_req_tok_s=statistics.mean(ds) if ds else 0, n=len(rows),
               completion=sum(r["completion"] for r in rows), rows=rows)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[agent c{a.c}] agg(overlap >= 2) {agg:.1f} tok/s  mean per-request {res['mean_req_tok_s']:.1f}  time at k=1..4 {[round(tk[k]) for k in (1, 2, 3, 4)]} s  wall {wall:.0f}s", flush=True)


def do_edit(a):
    import pld_edit_tasks as pe
    tasks = pe.build_tasks(a.repo)
    cfgs = [c for c in pe.CONFIGS if c in a.configs.split(",")]
    log = []
    lock = threading.Lock()
    orig = pe.post

    def post(base, body, h=None):
        t0 = time.perf_counter()
        st, d = orig(base, body, h) if h else orig(base, body)
        t1 = time.perf_counter()
        with lock:
            n = (d.get("usage") or {}).get("completion_tokens", 0) if isinstance(d, dict) else 0
            sx = ((d.get("dgxi") or {}).get("stats") or {}) if isinstance(d, dict) else {}
            log.append(dict(t0=t0, t1=t1, status=st, completion=n, decode_ms=sx.get("decode_ms"), batch_cycles=sx.get("batch_cycles"), solo_cycles=sx.get("solo_cycles"),
                            pld=sx.get("pld")))
        return st, d
    pe.post = post
    t_begin = time.perf_counter()
    t_end = t_begin + a.budget_s
    results = []

    def worker(w):
        ti = w + a.offset
        while time.perf_counter() < t_end:
            t = tasks[ti % len(tasks)]
            for c in cfgs:
                if time.perf_counter() > t_end:
                    return
                r = pe.run_one(a.base, t, c, 1000 + ti)
                with lock:
                    results.append(r)
                print(f"[edit c{a.c}] w{w} {t['id']} {c}: turns {r.get('turns')} completion {r.get('completion_tokens')} wall {r.get('wall_s')} status {r.get('status')}", flush=True)
            ti += a.c

    th = [threading.Thread(target=worker, args=(w,)) for w in range(a.c)]
    [t.start() for t in th]
    [t.join() for t in th]
    wall = time.perf_counter() - t_begin
    inwin = [x for x in log if x["status"] == 200 and x["t1"] <= t_end]
    tok_win = sum(x["completion"] for x in inwin)
    tot = sum(x["completion"] for x in log if x["status"] == 200)
    dec = [x for x in log if x["status"] == 200 and x.get("decode_ms")]
    pooled = sum(max(x["completion"] - 1, 0) for x in dec) / (sum(x["decode_ms"] for x in dec) / 1000.0) if dec else 0
    res = dict(kind="edit", c=a.c, wall_s=wall, budget_s=a.budget_s, tok_per_wall_s_in_budget=tok_win / a.budget_s, total_completion=tot, total_wall_tok_s=tot / wall,
               pooled_req_decode_tok_s=pooled, requests=len(log), errors=sum(1 for x in log if x["status"] != 200),
               batch_cycles=sum(x.get("batch_cycles") or 0 for x in log), solo_cycles=sum(x.get("solo_cycles") or 0 for x in log), tasks=len(results),
               bad_edits=sum(r.get("bad_edits", 0) for r in results), ok_edits=sum(r.get("ok_edits", 0) for r in results))
    json.dump(dict(summary=res, results=results, log=log), open(a.out, "w"), indent=1, default=str)
    print(f"[edit c{a.c}] {tok_win / a.budget_s:.1f} tok/s over the budget window (completion tokens of requests finished in it / budget), total {tot} tokens in {wall:.0f}s, pooled per-request decode "
          f"{pooled:.1f}, batch cycles {res['batch_cycles']} solo {res['solo_cycles']}, errors {res['errors']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["agent", "edit"])
    ap.add_argument("--base", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--repo", default=ROOT)
    ap.add_argument("--c", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--salt", default="br")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--targets", default="20,24,28,32,36,40,44,48")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--budget-s", type=float, default=240)
    ap.add_argument("--configs", default="sampled_nothink,sampled_think")
    ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    {"agent": do_agent, "edit": do_edit}[a.mode](a)


if __name__ == "__main__":
    main()
