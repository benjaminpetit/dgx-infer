#!/usr/bin/env python3
"""Review 2 (M2): decode rate of the OTHER users while one long prompt prefills (stdlib client, live q4m server).

Starts --decoders streaming completions (a short prompt, max_tokens large, temperature 0), waits until they decode steadily, measures their rate for
--base-s seconds (baseline), then sends one long cold prompt (token ids of a needle prompt) and measures the decoders' rate until that request has
answered. Rate = streamed content events per second (an event carries one cycle's tokens) x the mean tokens per event of the run.
usage: m2_prefill_share.py --base http://127.0.0.1:8000 --needle /src/goldens/q4m/needles/n512k_d50/tokens.json --json OUT.json [--decoders 3]"""
import argparse
import http.client
import json
import threading
import time
import urllib.parse


def stream_decoder(base, idx, stop, ev, out):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
    body = {"model": "m", "prompt": f"Write a very long story about a lighthouse keeper, part {idx}. Begin:", "max_tokens": 20000, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    c.request("POST", "/v1/completions", json.dumps(body), {"content-type": "application/json"})
    r = c.getresponse()
    buf = b""
    while not stop.is_set():
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        d = line[5:].strip()
        if d == b"[DONE]":
            break
        try:
            j = json.loads(d)
        except ValueError:
            continue
        if j.get("choices") and j["choices"][0].get("text"):
            out.append(time.time())
            ev.set()
        if j.get("usage"):
            out.append(("usage", j["usage"]["completion_tokens"]))
    c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--needle", required=True)
    ap.add_argument("--decoders", type=int, default=3)
    ap.add_argument("--base-s", type=float, default=8.0)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    ids = json.load(open(a.needle))["input_ids"]
    stop = threading.Event()
    outs = [[] for _ in range(a.decoders)]
    evs = [threading.Event() for _ in range(a.decoders)]
    th = [threading.Thread(target=stream_decoder, args=(a.base, i, stop, evs[i], outs[i]), daemon=True) for i in range(a.decoders)]
    for t in th:
        t.start()
    for e in evs:
        e.wait(120)
    time.sleep(3.0)
    t0 = time.time()
    time.sleep(a.base_s)
    t1 = time.time()
    u = urllib.parse.urlparse(a.base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=a.timeout)
    t_send = time.time()
    c.request("POST", "/v1/completions", json.dumps({"model": "m", "prompt": ids, "max_tokens": 8, "temperature": 0}), {"content-type": "application/json"})
    r = c.getresponse()
    data = r.read()
    t_resp = time.time()
    stop.set()

    def ev_count(o, lo, hi):
        return sum(1 for x in o if not isinstance(x, tuple) and lo <= x <= hi)

    base_rate = [ev_count(o, t0, t1) / (t1 - t0) for o in outs]
    pf_rate = [ev_count(o, t_send, t_resp) / (t_resp - t_send) for o in outs]
    tot_ev = sum(ev_count(o, 0, 1e18) for o in outs)
    # mean tokens per event: the decoders' usage arrives at the end, which is not reached (we stop early): use the measured 1.8 as a documented default
    res = {"prompt_tokens": len(ids), "status": r.status, "prefill_request_s": t_resp - t_send, "decoders": a.decoders,
           "events_per_s_baseline": base_rate, "events_per_s_during_prefill": pf_rate,
           "events_total": tot_ev, "answer": data[:200].decode("utf-8", "replace")}
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
