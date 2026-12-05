#!/usr/bin/env python3
"""Q7 live gates against a running q4m server (stdlib only; runs on the host, no GPU lock needed: the server owns the GPU).
  greedy  : /v1/completions on token-id prompts, temperature 0, == the in-engine spec_generate ids (build/q4m/q7/ref.json from q4m_serve_check.py ref)
  reuse   : turn 1, then the follow-up (snapshot hit: cached_tokens > 0) == the cold in-engine run; then an unrelated request (Q8: it no longer evicts), the
            follow-up again (cached_tokens > 0) == the same reference
  bad     : malformed / hostile requests answer 4xx and the server stays healthy and still correct
  long    : a chat request of about --tokens prompt tokens (python stdlib source + a question), streamed; TTFT, tok/s, finish
  cancel  : a streaming request closed by the client after the first chunk (also during a long prefill with --during-prefill): the next request is not blocked
usage: q4m_http_gates.py {greedy|reuse|bad|long|cancel} --base http://127.0.0.1:8000 [--ref FILE] [--json FILE]"""
import argparse
import glob
import http.client
import json
import os
import sys
import time
import urllib.parse

STOP_NOTE = "token_ids of x-dgxi-debug include the stop token"


TIMEOUT = 900  # review 2 (H3): default client timeout (s); the LX windows raise it (a cold 512K prompt takes about 3 minutes, a 1M one 10+)


def req(base, path, body=None, method="POST", headers=None, timeout=None, raw=False):
    timeout = TIMEOUT if timeout is None else timeout
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    h = {"content-type": "application/json"}
    h.update(headers or {})
    c.request(method, path, body if raw else (json.dumps(body) if body is not None else None), h)
    r = c.getresponse()
    data = r.read()
    c.close()
    try:
        return r.status, json.loads(data)
    except ValueError:
        return r.status, data


def complete(base, ids, n, **kw):
    t0 = time.perf_counter()
    st, d = req(base, "/v1/completions", dict({"model": "m", "prompt": ids, "max_tokens": n, "temperature": 0}, **kw), headers={"x-dgxi-debug": "1"})
    dt = time.perf_counter() - t0
    if st != 200:
        return st, d, dt
    return st, {"ids": d["dgxi"]["token_ids"], "cached": d["usage"]["prompt_tokens_details"]["cached_tokens"], "P": d["usage"]["prompt_tokens"],
                "finish": d["choices"][0]["finish_reason"], "stats": d["dgxi"]["stats"], "http_ttft_ms": d["dgxi"]["http_ttft_ms"]}, dt


class Gates:
    def __init__(self):
        self.rows = []
        self.fails = []

    def check(self, tag, ok, info=""):
        print(("PASS " if ok else "FAIL ") + tag, info, flush=True)
        self.rows.append({"gate": tag, "ok": bool(ok), "info": info})
        if not ok:
            self.fails.append(tag)


def health(base):
    st, d = req(base, "/health", method="GET", timeout=10)
    return st == 200 and d.get("status") == "ok"


def cmd_greedy(a, G):
    ref = json.load(open(a.ref))
    prompts = json.load(open(a.prompts))
    for name, p in prompts.items():
        if name not in ref["ref"]:
            continue
        st, d, dt = complete(a.base, p, ref["n"])
        ok = st == 200 and d["ids"] == ref["ref"][name]
        G.check(f"H1 greedy HTTP == in-engine spec_generate {name}", ok,
                f"P={len(p)} n={len(d['ids']) if st == 200 else d} finish={d.get('finish') if st == 200 else ''} ttft_engine={d['stats']['ttft_ms']:.0f}ms" if st == 200 else str(d))


def cmd_reuse(a, G):
    ref = json.load(open(a.ref))
    prompts = json.load(open(a.prompts))
    n = ref["n"]
    for name, fp in ref["followup_prompts"].items():
        st, d1, _ = complete(a.base, prompts[name], n)
        st, d2, _ = complete(a.base, fp, n)
        G.check(f"H2 follow-up with checkpoint == cold in-engine {name}", st == 200 and d2["ids"] == ref["followup_ref"][name] and d2["cached"] > 0,
                f"P={d2['P']} cached={d2['cached']} ttft_engine={d2['stats']['ttft_ms']:.0f}ms restore={d2['stats'].get('restore_ms', 0):.1f}ms")
        complete(a.base, [5, 6, 7, 8, 9, 10], 4)
        st, d3, _ = complete(a.base, fp, n)  # Q8: an unrelated request does not evict the conversation any more
        G.check(f"H2 hit again after an unrelated request == same {name}", st == 200 and d3["ids"] == ref["followup_ref"][name] and d3["cached"] > 0,
                f"cached={d3['cached']} ttft_engine={d3['stats']['ttft_ms']:.0f}ms (cached run {d2['stats']['ttft_ms']:.0f}ms)")


def cmd_bad(a, G):
    base = a.base
    cases = [
        ("not json", dict(raw=True, body=b"{nope")),
        ("logprobs 21", dict(body={"model": "m", "prompt": [1, 2, 3], "max_tokens": 4, "logprobs": 21})),
        ("chat top_logprobs 21", dict(path="/v1/chat/completions", body={"model": "m", "messages": [{"role": "user", "content": "hi"}], "logprobs": True, "top_logprobs": 21, "max_tokens": 4})),
        ("id out of range", dict(body={"model": "m", "prompt": [1, 2, 99999999], "max_tokens": 4})),
        ("negative id", dict(body={"model": "m", "prompt": [1, -2, 3], "max_tokens": 4})),
        ("one-token prompt", dict(body={"model": "m", "prompt": [5], "max_tokens": 4})),
        ("empty prompt", dict(body={"model": "m", "prompt": [], "max_tokens": 4})),
        ("max_tokens 0", dict(body={"model": "m", "prompt": [1, 2, 3], "max_tokens": 0})),
        ("max_tokens string", dict(body={"model": "m", "prompt": [1, 2, 3], "max_tokens": "x"})),
        ("temperature -1", dict(body={"model": "m", "prompt": [1, 2, 3], "max_tokens": 4, "temperature": -1})),
        ("17 stop ids", dict(body={"model": "m", "prompt": [1, 2, 3], "max_tokens": 4, "stop_token_ids": list(range(17))})),
        ("prompt too long", dict(body={"model": "m", "prompt": [7] * 131100, "max_tokens": 4})),
        ("chat no messages", dict(path="/v1/chat/completions", body={"model": "m", "messages": []})),
        ("anthropic bad", dict(path="/v1/messages", body={"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": 5}]})),
    ]
    for tag, c in cases:
        st, d = req(base, c.get("path", "/v1/completions"), c["body"], raw=c.get("raw", False), timeout=120)
        G.check(f"H4 bad request '{tag}' -> 4xx", 400 <= st < 500, f"{st} {str(d)[:90]}")
    G.check("H4 server healthy after bad requests", health(base))
    st, d = req(base, "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "Say hello."}], "logprobs": True, "top_logprobs": 2,
                                               "max_tokens": 6, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    ent = d["choices"][0]["logprobs"]["content"] if st == 200 else []
    G.check("H4 chat logprobs (slow host-logits path) answers with log-probs", st == 200 and len(ent) > 0 and all(e["logprob"] <= 0 and len(e["top_logprobs"]) == 2 for e in ent),
            f"{st} {len(ent)} entries")
    ref = json.load(open(a.ref))
    prompts = json.load(open(a.prompts))
    name = "strata128"
    st, d, _ = complete(base, prompts[name], ref["n"])
    G.check("H4 greedy still equal to the reference after bad requests", st == 200 and d["ids"] == ref["ref"][name])


def long_text(tokens_target, per_token_chars=3.6):
    import sysconfig
    files = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "**", "*.py"), recursive=True))
    txt, want = "", int(tokens_target * per_token_chars)
    for f in files:
        try:
            txt += f"# ---- {os.path.relpath(f)}\n" + open(f, errors="ignore").read() + "\n"
        except OSError:
            pass
        if len(txt) >= want:
            break
    return txt[:want]


def stream_chat(base, text, n, close_after=None, timeout=1800, thinking=False):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": thinking}}
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json", "x-dgxi-debug": "1"})
    r = c.getresponse()
    if r.status != 200:
        return {"status": r.status, "body": r.read()[:300]}
    t_first = t_end = None
    chunks, final, fin = 0, None, None
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data: "):
            continue
        if line[6:] == b"[DONE]":
            break
        d = json.loads(line[6:])
        if d.get("choices"):
            dl = d["choices"][0].get("delta", {})
            if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                now = time.perf_counter()
                t_first = t_first or now
                t_end = now
                chunks += 1
                if close_after and chunks >= close_after:
                    c.close()
                    return {"closed_at": now - t0, "ttft": t_first - t0}
            fin = d["choices"][0].get("finish_reason") or fin
        if d.get("usage"):
            final = d
    c.close()
    u_ = final["usage"]
    st = final["dgxi"]["stats"]
    return {"status": 200, "P": u_["prompt_tokens"], "completion": u_["completion_tokens"], "ttft_s": (t_first or t0) - t0, "finish": fin,
            "http_tps": (u_["completion_tokens"] - 1) / (t_end - t_first) if t_end and t_first and t_end > t_first else 0.0,
            "engine_tps": (st["completion_tokens"] - 1) / st["decode_ms"] * 1000 if st.get("decode_ms") else 0.0, "engine_ttft_ms": st.get("ttft_ms"),
            "cached": u_["prompt_tokens_details"]["cached_tokens"], "total_s": time.perf_counter() - t0, "tok_per_cycle": st["emitted"] / st["cycles"] if st.get("cycles") else None}


def cmd_long(a, G):
    text = long_text(a.tokens) + "\n\nQuestion: in one sentence, what kind of source code is this?"
    if a.evict:  # an unrelated request drops the prefix checkpoint: the long request is cold
        complete(a.base, [5, 6, 7, 8, 9, 10], 4)
    r = stream_chat(a.base, text, a.n)
    G.check(f"H5 long request ~{a.tokens} tokens", r.get("status") == 200 and r.get("completion", 0) > 0 and r.get("finish") in ("stop", "length"),
            json.dumps(r))
    G.rows[-1]["result"] = r
    if a.followup and r.get("status") == 200:  # the same prompt again: the checkpoint covers all but the last chunk
        r2 = stream_chat(a.base, text, a.n)
        G.check(f"H5 repeat of the long request uses the checkpoint", r2.get("status") == 200 and r2.get("cached", 0) > 0, json.dumps(r2))
        G.rows[-1]["result"] = r2


def cmd_cancel(a, G):
    text = long_text(a.tokens) + "\n\nQuestion: summarize."
    t0 = time.perf_counter()
    if a.during_prefill:  # open the request and drop the connection before the first token
        u = urllib.parse.urlparse(a.base)
        c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=60)
        body = {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": 64, "temperature": 0, "stream": True}
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
        time.sleep(a.delay)
        c.close()
        r = {"closed_at": time.perf_counter() - t0}
    else:
        r = stream_chat(a.base, text, 512, close_after=3)
    # the next request must not wait for the abandoned one
    time.sleep(0.2)
    t1 = time.perf_counter()
    st, d, dt = complete(a.base, [11, 12, 13, 14, 15, 16], 8)
    G.check(f"H6 next request after a client {'disconnect during prefill' if a.during_prefill else 'disconnect while streaming'} is served promptly",
            st == 200 and dt < a.limit, f"{dt:.2f}s (limit {a.limit}s) first request {r}")
    G.check("H6 server healthy", health(a.base))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["greedy", "reuse", "bad", "long", "cancel"])
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--ref", default="build/q4m/q7/ref.json")
    ap.add_argument("--prompts", default="build/q4m/q7/prompts.json")
    ap.add_argument("--tokens", type=int, default=8000)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--followup", action="store_true")
    ap.add_argument("--evict", action="store_true")
    ap.add_argument("--during-prefill", action="store_true")
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--limit", type=float, default=10.0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    G = Gates()
    {"greedy": cmd_greedy, "reuse": cmd_reuse, "bad": cmd_bad, "long": cmd_long, "cancel": cmd_cancel}[a.cmd](a, G)
    if a.json:
        json.dump({"cmd": a.cmd, "rows": G.rows, "fails": G.fails}, open(a.json, "w"), indent=1)
    print("FAILS:", G.fails)
    sys.exit(1 if G.fails else 0)


if __name__ == "__main__":
    main()
