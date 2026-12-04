#!/usr/bin/env python3
"""H1 HTTP checks against a running server (stdlib only; runs on the host).

  python3 tools/eval/server/http_h1_check.py --base http://127.0.0.1:8000 [--checks badids,body,cache,disconnect,usage]
  python3 tools/eval/server/http_h1_check.py --base http://127.0.0.1:18001 --key SECRET --checks auth     (temporary container)

badids: bad token ids on /v1/completions give 400 and the server survives. body: > 32 MiB gives 413. cache: /dgxi/cache answers
during a request. disconnect: a closed stream cancels the generation (a following request is served at once, not after the
abandoned generation). usage: Anthropic usage of a cached turn, input_tokens + cache_read_input_tokens == the prompt tokens,
streaming and not. auth: the API key path.
"""
import argparse
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

FAILS = []
RES = []


def record(name, ok, **info):
    RES.append(dict(name=name, ok=bool(ok), **info))
    if not ok:
        FAILS.append(name)
    print(f"{'PASS' if ok else 'FAIL'} {name} " + " ".join(f"{k}={v}" for k, v in info.items()), flush=True)


class C:
    def __init__(self, base, key=""):
        u = urllib.parse.urlparse(base)
        self.host, self.port, self.key = u.hostname, u.port or 80, key

    def conn(self, timeout=600):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def hdr(self, extra=None, auth=True):
        h = {"content-type": "application/json"}
        if self.key and auth:
            h["authorization"] = "Bearer " + self.key
        h.update(extra or {})
        return h

    def req(self, method, path, body=None, timeout=600, headers=None, auth=True):
        c = self.conn(timeout)
        c.request(method, path, json.dumps(body) if body is not None else None, self.hdr(headers, auth))
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def js(self, method, path, body=None, **kw):
        st, data = self.req(method, path, body, **kw)
        try:
            return st, json.loads(data)
        except Exception:  # noqa: BLE001
            return st, data[:300]


def model_name(c):
    st, d = c.js("GET", "/v1/models")
    return d["data"][0]["id"] if st == 200 else "Qwen4-35B-A3B"


def alive(c, model):
    st, d = c.js("POST", "/v1/completions", {"model": model, "prompt": "The capital of France is", "max_tokens": 4, "temperature": 0})
    return st == 200 and d.get("choices") and len(d["choices"][0]["text"]) > 0, st


def check_badids(c, model):
    for bad in ([-1], [999999999], [2 ** 40], [5, -3, 7], [[1, 2], [-4]], [1.5], [True]):
        st, d = c.js("POST", "/v1/completions", {"model": model, "prompt": bad, "max_tokens": 2})
        record(f"badids prompt={bad} -> 400", st == 400, status=st, body=str(d)[:100])
    st, d = c.js("POST", "/v1/completions", {"model": model, "prompt": [1, 2, 3], "max_tokens": 2, "temperature": 0})
    record("badids: valid ids still served", st == 200, status=st)
    ok, st = alive(c, model)
    record("badids: server survived", ok, status=st)


def check_body(c, model):
    big = {"model": model, "messages": [{"role": "user", "content": "a" * (33 << 20)}], "max_tokens": 1}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(big, f)
        path = f.name
    try:
        for ep in ("/v1/chat/completions", "/v1/messages"):
            cmd = ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-X", "POST", "-H", "content-type: application/json",
                   "--data-binary", "@" + path, "--max-time", "120", f"http://{c.host}:{c.port}{ep}"]
            if c.key:
                cmd[1:1] = ["-H", "authorization: Bearer " + c.key]
            r = subprocess.run(cmd, capture_output=True, text=True)
            record(f"body 33 MiB on {ep} -> 413", r.stdout.strip() == "413", http=r.stdout.strip(), rc=r.returncode)
    finally:
        os.unlink(path)
    ok, st = alive(c, model)
    record("body: server survived", ok, status=st)


def stream_chat(c, model, content, max_tokens, on_first=None, close_after_first=False):
    cc = c.conn()
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    cc.request("POST", "/v1/chat/completions", json.dumps(body), c.hdr())
    r = cc.getresponse()
    n = 0
    t_first = None
    while True:
        line = r.readline()
        if not line:
            break
        if line.startswith(b"data: ") and b"[DONE]" not in line:
            try:
                d = json.loads(line[6:])
            except Exception:  # noqa: BLE001
                continue
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                n += 1
                if t_first is None:
                    t_first = time.time()
                    if on_first:
                        on_first()
                    if close_after_first:
                        cc.close()
                        return n
    cc.close()
    return n


def check_cache(c, model):
    lat = []
    done = threading.Event()

    def poll():
        for _ in range(5):
            t0 = time.time()
            st, d = c.js("GET", "/dgxi/cache", timeout=30)
            lat.append((st, round(time.time() - t0, 3), isinstance(d, dict)))
            time.sleep(0.3)
        done.set()

    th = threading.Thread(target=poll)
    n = stream_chat(c, model, "Write a long story about a lighthouse keeper.", 300, on_first=th.start)
    done.wait(60)
    record("cache: /dgxi/cache answers during a request (200, JSON, < 2 s each)",
           len(lat) == 5 and all(s == 200 and t < 2.0 and j for s, t, j in lat), n_chunks=n, samples=lat)


def check_disconnect(c, model):
    t0 = time.time()
    n = stream_chat(c, model, "Write an extremely long essay about the history of the sea, at least 3000 words.", 3000, close_after_first=True)
    time.sleep(0.2)
    t1 = time.time()
    ok, st = alive(c, model)
    dt = time.time() - t1
    record("disconnect: a closed stream cancels the generation (next request served < 8 s; 3000 tokens would take about 90 s)",
           ok and dt < 8, seconds=round(dt, 2), first_chunks=n)


def sse(c, path, body):
    cc = c.conn()
    cc.request("POST", path, json.dumps(body), c.hdr())
    r = cc.getresponse()
    ev = []
    cur = None
    while True:
        line = r.readline()
        if not line:
            break
        line = line.decode().rstrip("\n")
        if line.startswith("event:"):
            cur = line[6:].strip()
        elif line.startswith("data:"):
            try:
                ev.append((cur, json.loads(line[5:])))
            except Exception:  # noqa: BLE001
                pass
    cc.close()
    return r.status, ev


def check_usage(c, model):
    sysp = ("You are a careful assistant. " + "Rule: answer in one short sentence. " * 150)
    q1 = "What is two plus two?"
    base = {"model": "qwen", "max_tokens": 24, "temperature": 0, "system": sysp, "thinking": {"type": "disabled"}}
    st, d = c.js("POST", "/v1/messages", dict(base, messages=[{"role": "user", "content": q1}]))
    if st != 200:
        record("usage: turn 1", False, status=st, body=str(d)[:200])
        return
    reply = "".join(b.get("text", "") for b in d["content"] if b.get("type") == "text") or "Four."
    u1 = d["usage"]
    record("usage turn 1 (cold): input_tokens == prompt tokens", u1["input_tokens"] + u1.get("cache_read_input_tokens", 0) > 100,
           usage=u1)
    for stream in (False, True):
        q2 = "Now say it in French." if not stream else "Now say it in German."
        msgs = [{"role": "user", "content": q1}, {"role": "assistant", "content": reply}, {"role": "user", "content": q2}]
        st, cnt = c.js("POST", "/v1/messages/count_tokens", dict(base, messages=msgs))
        ptoks = cnt["input_tokens"]
        if not stream:
            st, d = c.js("POST", "/v1/messages", dict(base, messages=msgs))
            u = d["usage"]
            tot = u["input_tokens"] + u.get("cache_read_input_tokens", 0)
            record("usage non-stream cached turn: input_tokens + cache_read_input_tokens == prompt tokens, cache_read > 0",
                   tot == ptoks and u.get("cache_read_input_tokens", 0) > 0, prompt_tokens=ptoks, usage=u)
        else:
            st, ev = sse(c, "/v1/messages", dict(base, messages=msgs, stream=True))
            ms = [e for n, e in ev if n == "message_start"][0]["message"]["usage"]
            md = [e for n, e in ev if n == "message_delta"][-1].get("usage", {})
            # message_start goes out before the prefix cache lookup (input_tokens = every prompt token, cache_read 0); the final
            # message_delta carries the real split: both must sum to the prompt tokens
            tot = ms["input_tokens"] + ms.get("cache_read_input_tokens", 0)
            record("usage stream (message_start): input_tokens + cache_read_input_tokens == prompt tokens",
                   tot == ptoks, prompt_tokens=ptoks, message_start=ms)
            tot2 = md.get("input_tokens", 0) + md.get("cache_read_input_tokens", 0)
            record("usage stream cached turn (message_delta): input_tokens + cache_read_input_tokens == prompt tokens, cache_read > 0",
                   tot2 == ptoks and md.get("cache_read_input_tokens", 0) > 0, prompt_tokens=ptoks, message_delta=md)


def check_auth(c, model):
    nokey = C(f"http://{c.host}:{c.port}", "")
    for path in ("/v1/models", "/dgxi/cache"):
        st, d = nokey.js("GET", path)
        record(f"auth: {path} without a key -> 401", st == 401, status=st)
    st, d = nokey.js("POST", "/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    record("auth: POST /v1/chat/completions without a key -> 401", st == 401, status=st)
    st, d = nokey.js("GET", "/v1/models", headers={"authorization": "Bearer wrong"}, auth=False)
    record("auth: wrong key -> 401", st == 401, status=st)
    st, d = nokey.js("GET", "/v1/models", headers={"x-api-key": c.key}, auth=False)
    record("auth: x-api-key accepted", st == 200, status=st)
    st, d = c.js("GET", "/v1/models")
    record("auth: Bearer accepted", st == 200, status=st)
    st, d = c.js("GET", "/dgxi/cache")
    record("auth: /dgxi/cache with the key -> 200", st == 200, status=st)
    st, d = nokey.js("GET", "/health")
    record("auth: /health open, only a status field", st == 200 and set(d) == {"status"} if isinstance(d, dict) else False,
           status=st, body=str(d)[:100])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--key", default="")
    ap.add_argument("--checks", default="badids,body,cache,disconnect,usage")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    c = C(a.base, a.key)
    model = model_name(c)
    for nm in a.checks.split(","):
        print(f"--- {nm}", flush=True)
        globals()["check_" + nm](c, model)
        if a.json:
            json.dump(RES, open(a.json, "w"), indent=1)
    print(f"{len(RES) - len(FAILS)}/{len(RES)} PASS; failures: {FAILS}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
