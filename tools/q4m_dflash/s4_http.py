#!/usr/bin/env python3
"""S4 HTTP gates against a running q4m server (stdlib only; the server owns the GPU). Uses the conversations of `s4_gates.py ref` (non-speculative greedy outputs):

  seq     per conversation: turn 1, turn 2 (restored from the prefix cache), turn 3 (one edited token: partial hit); temperature 0, token-id prompts through /v1/completions.
          Gates: output ids == the non-speculative reference; cached_tokens > 0 where a hit is expected; timing (decode tok/s, tokens per cycle, TTFT, drafter) per turn
  conc    4 concurrent greedy requests (the first turns of 4 conversations, cold): every output == its reference (one DFlash owner, the others MTP)
usage: s4_http.py MODE --base http://127.0.0.1:8001 --ref REF.json --json OUT"""
import argparse
import concurrent.futures as cf
import http.client
import json
import statistics
import sys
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
    st = d["dgxi"]["stats"]
    return d["dgxi"]["token_ids"], d["usage"]["prompt_tokens_details"]["cached_tokens"], st, dt


def trim(ids, stops=(248046, 248044)):
    return ids  # the debug token_ids include the stop token (as the reference does)


def row(st, cached, P, dt, ids):
    n = st.get("completion_tokens", len(ids))
    dms = st.get("decode_ms", 0) or 0
    return dict(P=P, cached=cached, n=n, tps=(n - 1) / dms * 1000 if dms > 0 else 0.0, tok_cycle=st.get("emitted", 0) / max(st.get("cycles", 0), 1), ttft_ms=st.get("ttft_ms"),
                total_s=dt, drafter=st.get("drafter"), drafter_end=st.get("drafter_end"), acc=st.get("acc"), cycles=st.get("cycles"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["seq", "conc"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--convs", type=int, default=10)
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    n = ref["n"]
    convs = ref["convs"][: a.convs]
    gates, rows = [], []

    def gate(tag, ok, info=""):
        print(("PASS " if ok else "FAIL ") + tag, info, flush=True)
        gates.append(dict(gate=tag, ok=bool(ok), info=info))

    if a.mode == "seq":
        for c in convs:
            i = c["i"]
            turns = [("turn1", c["p1"], c["o1"], False), ("turn2", c["p2"], c["o2"], True), ("turn3", c["p3"], c["o3"], False)]  # turn 3: no snap_at over HTTP, so no entry before the edit
            if "p4" in c:  # turn 4: turn 2 with one token edited near its end: restores the turn-2 / turn-1 entry, prefills the tail (a partial-prefix hit)
                turns.append(("turn4", c["p4"], c["o4"], True))
            for tag, p, o, expect in turns:
                ids, cached, st, dt = post(a.base, p, n)
                r = row(st, cached, len(p), dt, ids)
                r.update(conv=i, turn=tag)
                rows.append(r)
                gate(f"conv{i} {tag} == non-spec reference", ids == o, f"P={len(p)} cached={cached} drafter={r['drafter']}/{r['drafter_end']} {r['tps']:.1f} tok/s tok/cycle {r['tok_cycle']:.2f} ttft {r['ttft_ms']:.0f} ms")
                if expect:
                    gate(f"conv{i} {tag} prefix-cache hit", cached > 0, f"cached={cached}")
        for tag in ("turn1", "turn2", "turn3", "turn4"):
            rr = [r for r in rows if r["turn"] == tag]
            if not rr:
                continue
            print(f"{tag}: median tok/s {statistics.median(r['tps'] for r in rr):.1f}, mean tok/s {statistics.mean(r['tps'] for r in rr):.1f}, "
                  f"tok/cycle {statistics.mean(r['tok_cycle'] for r in rr):.3f}, median ttft {statistics.median(r['ttft_ms'] for r in rr):.0f} ms", flush=True)
    else:
        sel = convs[:4]
        with cf.ThreadPoolExecutor(4) as ex:
            futs = [ex.submit(post, a.base, c["p1"], n) for c in sel]
            for c, f in zip(sel, futs):
                ids, cached, st, dt = f.result()
                r = row(st, cached, len(c["p1"]), dt, ids)
                r.update(conv=c["i"], turn="conc")
                rows.append(r)
                gate(f"conc conv{c['i']} == non-spec reference", ids == c["o1"], f"drafter={r['drafter']}/{r['drafter_end']} slot-peak={st.get('peak_active')} {r['tps']:.1f} tok/s")
    nfail = sum(1 for g in gates if not g["ok"])
    print(f"==== {len(gates) - nfail}/{len(gates)} gates pass", flush=True)
    json.dump(dict(gates=gates, rows=rows), open(a.json, "w"), indent=1)
    sys.exit(0 if nfail == 0 else 1)


if __name__ == "__main__":
    main()
