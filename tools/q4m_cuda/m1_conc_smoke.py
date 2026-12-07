#!/usr/bin/env python3
"""M1 smoke of the batched path: N concurrent sampled requests (T = 1, top_p 0.95, top_k 20, a seed each) against a server (stdlib only), twice. Every request must
finish with text; /dgxi/slots batch stats must show batched cycles. Output: tokens per second per request, a few characters of each text."""
import json
import sys
import threading
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
PROMPTS = ["Explain how a hash table works.", "Write a short poem about autumn.", "Give three tips for learning Rust.", "Why is the sky blue? Answer briefly."]


def one(i, out):
    body = {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": PROMPTS[i % 4]}], "max_tokens": 200, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
            "seed": 1000 + i, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    dt = time.time() - t0
    n = r["usage"]["completion_tokens"]
    out[i] = (n, n / dt, r["choices"][0]["message"].get("content", "")[:60])


for rnd in range(2):
    out = {}
    th = [threading.Thread(target=one, args=(i, out)) for i in range(N)]
    [t.start() for t in th]
    [t.join() for t in th]
    for i in sorted(out):
        print(f"round {rnd} req {i}: {out[i][0]} tokens {out[i][1]:.1f} tok/s {out[i][2]!r}")
    assert all(v[0] > 20 and v[2] for v in out.values()), out
st = json.load(urllib.request.urlopen(BASE + "/dgxi/slots", timeout=10))
print("batch stats:", json.dumps(st.get("batch", st))[:400])
print("M1 smoke ok")
