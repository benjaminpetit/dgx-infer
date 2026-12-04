#!/usr/bin/env python3
"""Quick reference-server probe (stdlib only): greedy chat answer + 1-user decode speed at ~128 and ~8K prompt tokens.
usage: speedprobe.py PORT OUT.json [--tag T]"""
import json
import sys
import time
import urllib.request

port = int(sys.argv[1])
out = sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
base = f"http://127.0.0.1:{port}"


def post(path, body, stream=False):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=1800)


def tok_count(text):
    r = json.load(post("/tokenize", {"model": "qwen4", "prompt": text, "add_special_tokens": False}))
    return r["count"]


def make_prompt(src, target):
    lo, hi = 0, len(src)
    while hi - lo > 40:
        mid = (lo + hi) // 2
        if tok_count(src[:mid]) < target:
            lo = mid
        else:
            hi = mid
    return src[:hi]


def run(prompt, n=256):
    body = {"model": "qwen4", "prompt": prompt, "max_tokens": n, "temperature": 0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.time()
    first = None
    usage = None
    chunks = 0
    for line in post("/v1/completions", body):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
        if d.get("choices") and d["choices"][0].get("text"):
            chunks += 1
            if first is None:
                first = time.time()
    t1 = time.time()
    nt = usage["completion_tokens"]
    return {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": nt, "ttft_s": first - t0,
            "decode_tok_s": (nt - 1) / (t1 - first), "chunks": chunks}


res = {"tag": tag}
msgs = [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}]
for think in (False, True):
    r = json.load(post("/v1/chat/completions", {"model": "qwen4", "messages": msgs, "temperature": 0, "max_tokens": 600,
                                                 "chat_template_kwargs": {"enable_thinking": think}}))
    res["chat_think" if think else "chat_nothink"] = r["choices"][0]["message"]
src = ""
for f in ("/src/docs/qwen4_plan.md",):
    try:
        src += open(f.replace("/src", __import__("os").getcwd())).read() + "\n"
    except Exception:
        pass
res["speed"] = {}
for target in (128, 8192):
    p = make_prompt(src, target)
    run(p[:200], 8)  # warm
    res["speed"][str(target)] = [run(p, 256) for _ in range(2)]
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
