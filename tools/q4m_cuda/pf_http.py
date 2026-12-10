#!/usr/bin/env python3
"""PF: TTFT over HTTP (stdlib only; the server on :8001 owns the GPU). Prompts are token-id prefixes of the frozen real-text prompt goldens/long/l128k.
  ttft   per --reps: cold request of N tokens (unique 8-token salt at the start, so no cache hit), then the follow-up = the same N tokens + --tail new tokens (prefix
         restore at the last 1024-row snapshot + tail prefill). Client wall time, server ttft / prefill / restore / queue / cache-save, cached tokens, token ids (greedy).
usage: pf_http.py ttft --base http://127.0.0.1:8001 --long goldens/long --n 30000 --tail 1000 --reps 3 --json OUT"""
import argparse
import hashlib
import http.client
import json
import statistics
import time
import urllib.parse


def post(base, ids, n, timeout=900):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = json.dumps({"model": "m", "prompt": ids, "max_tokens": n, "temperature": 0})
    t0 = time.perf_counter()
    c.request("POST", "/v1/completions", body, {"content-type": "application/json", "x-dgxi-debug": "1"})
    r = c.getresponse()
    data = r.read()
    dt = time.perf_counter() - t0
    c.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:300]!r}")
    d = json.loads(data)
    return d["dgxi"]["token_ids"], d["usage"]["prompt_tokens_details"]["cached_tokens"], d["dgxi"]["stats"], dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ttft"])
    ap.add_argument("--base", default="http://127.0.0.1:8001")
    ap.add_argument("--long", default="goldens/long")
    ap.add_argument("--src", default="l128k")
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--tail", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--salt", type=int, default=0)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    src = json.load(open(f"{a.long}/{a.src}/tokens.json"))["input_ids"]
    rows = []
    post(a.base, [1000 + (i * 7919) % 200000 for i in range(600)], 2)  # warm-up
    for rep in range(a.reps + 1):
        salt = [(5000 + a.salt * 101 + rep * 13 + i) % 200000 for i in range(8)]
        p1 = salt + src[8:a.n]
        p2 = p1 + src[a.n:a.n + a.tail]
        t1, c1, s1, d1 = post(a.base, p1, a.gen)
        t2, c2, s2, d2 = post(a.base, p2, a.gen)
        keep = ("ttft_ms", "prefill_ms", "restore_ms", "queue_ms", "cache_save_ms", "decode_ms", "snaps", "prefill_chunks", "drafter")
        r = dict(rep=rep, P1=len(p1), P2=len(p2),
                 cold=dict(wall_ms=d1 * 1000, cached=c1, **{k: s1.get(k) for k in keep}, toks=hashlib.sha1(json.dumps(t1).encode()).hexdigest()[:12]),
                 follow=dict(wall_ms=d2 * 1000, cached=c2, **{k: s2.get(k) for k in keep}, toks=hashlib.sha1(json.dumps(t2).encode()).hexdigest()[:12]))
        print(json.dumps(r), flush=True)
        if rep:  # rep 0 = warm-up of the sizes
            rows.append(r)
    summ = {}
    for k in ("cold", "follow"):
        for f in ("wall_ms", "ttft_ms", "prefill_ms", "restore_ms"):
            v = [r[k][f] for r in rows if r[k].get(f) is not None]
            if v:
                summ[f"{k}_{f}_median"] = statistics.median(v)
    print("SUMMARY", json.dumps(summ), flush=True)
    json.dump(dict(rows=rows, summary=summ), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
