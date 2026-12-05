#!/usr/bin/env python3
"""LX (1M context) HTTP gates against a q4m server started with --max-seq <N> (stdlib client; tools/q4m_cuda/http_lx.sh starts the server in the
same GPU window): the context limit (400 at the limit), a long request end to end (needle prompt as token ids through /v1/completions), the cached
follow-up (same prompt + answer + a short tail; cached_tokens > 0, TTFT), health, and the model listing.
usage: q4m_lx_http.py --base http://127.0.0.1:8123 --max-seq 1048576 --needle n1m_d50 --json FILE"""
import argparse
import json
import os
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from q4m_http_gates import Gates, complete, health, req  # noqa: E402


def mem_avail_gib():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable"):
            return int(ln.split()[1]) / 2**20
    return 0.0


class MinMem(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.min = mem_avail_gib()

    def run(self):
        while True:
            self.min = min(self.min, mem_avail_gib())
            time.sleep(0.5)


def main():
    mm = MinMem()
    mm.start()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8123")
    ap.add_argument("--max-seq", type=int, default=1048576)
    ap.add_argument("--needles", default="/src/goldens/q4m/needles")
    ap.add_argument("--needle", default="n1m_d50")
    ap.add_argument("--json", default="")
    ap.add_argument("--timeout", type=float, default=1800.0, help="client timeout in seconds (review 2 H3: a cold 512K prompt takes about 3 minutes, 1M at least 15)")
    a = ap.parse_args()
    import q4m_http_gates
    q4m_http_gates.TIMEOUT = a.timeout
    G = Gates()
    G.check("health", health(a.base))
    st, d = req(a.base, "/v1/models", method="GET", timeout=10)
    G.check("models max_model_len == max_seq", st == 200 and d["data"][0].get("max_model_len") == a.max_seq, json.dumps(d)[:200])
    # overflow: a prompt of exactly max_seq tokens, one beyond, and far beyond: 400 context_length_exceeded
    for P in (a.max_seq, a.max_seq + 1, a.max_seq + 5000):
        st, d, dt = complete(a.base, [1000 + (i % 500) for i in range(P)], 4)
        G.check(f"overflow P={P} -> 400", st == 400, f"{st} {json.dumps(d)[:160]} ({dt:.1f}s)")
    # review 2 (H3): the old check here sent a 2000-token prompt with max_tokens = max_seq: the server (correctly) lets it generate until the context is full, i.e. for
    # hours. The clamp is checked on the long request below instead (max_tokens = max_seq, room for a few tokens only).
    G.check("health after the overflow requests", health(a.base))
    # long request end to end
    t = json.load(open(os.path.join(a.needles, a.needle, "tokens.json")))
    ids = t["input_ids"]
    r1 = None
    st, r1, dt = complete(a.base, ids, a.max_seq)  # max_tokens far beyond the room: accepted and clamped to what is left of the context
    ok = st == 200
    G.check(f"long request end to end (P={len(ids)}, max_tokens = max_seq, clamped to the room)", ok and r1["finish"] in ("stop", "length") and len(r1["ids"]) <= a.max_seq - len(ids),
            f"{dt:.1f}s {json.dumps(r1)[:300] if ok else r1}")
    G.rows[-1]["result"] = r1
    if ok:
        # the answer: decode the ids through the server's tokenizer endpoint is not available; compare via a second request's text field
        st2, d2 = req(a.base, "/v1/completions", {"model": "m", "prompt": ids, "max_tokens": 64, "temperature": 0})
        txt = d2["choices"][0]["text"] if st2 == 200 else ""
        hit = [bool(re.search(rf"{nd['word']}\s*=\s*{nd['value']}\b", txt)) for nd in t["needles"]]
        G.check("long request: both needle values retrieved (the repeat request, served from the cache)", st2 == 200 and all(hit), f"{hit} {txt[:80]!r}")
        # cached follow-up: the prompt, the answer and a short tail
        fol = ids + r1["ids"] + ids[-8:]  # (the tail must leave room: P + answer + tail < max_seq)
        st3, r3, dt3 = complete(a.base, fol, 16)
        G.check("cached follow-up: cached_tokens > 0 and TTFT far below the cold prefill",
                st3 == 200 and r3["cached"] > 0 and r3["http_ttft_ms"] < 0.2 * r1["http_ttft_ms"],
                f"cold ttft {r1['http_ttft_ms']:.0f} ms, follow-up ttft {r3['http_ttft_ms'] if st3 == 200 else None} ms, cached {r3['cached'] if st3 == 200 else None} of {r3['P'] if st3 == 200 else None}")
        G.rows[-1]["result"] = r3
    G.check("health at the end", health(a.base))
    G.check("MemAvailable stayed above 10 GiB (the watchdog floor) during the whole run", mm.min > 10.0, f"minimum {mm.min:.1f} GiB, now {mem_avail_gib():.1f} GiB")
    if a.json:
        json.dump({"rows": G.rows, "fails": G.fails}, open(a.json, "w"), indent=1)
    print("FAILS:", G.fails)
    sys.exit(1 if G.fails else 0)


if __name__ == "__main__":
    main()
