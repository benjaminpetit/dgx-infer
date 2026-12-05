#!/usr/bin/env python3
"""Concurrency benchmark for OpenAI-compatible chat endpoints (standard library only, runs on the box).

  # 1. build the fixed prompt set once (needs a live endpoint to count tokens and hit the 4K-16K targets):
  python3 conc_bench.py prompts --out prompts.json --base-url http://127.0.0.1:8100/v1 --model qwen4
  # 2. run the levels against one engine:
  python3 conc_bench.py run --base-url http://127.0.0.1:8100/v1 --model qwen4 --prompts prompts.json \
      --levels 1,2,4,8 --temps 0,0.7 --per-slot 16 --label vllm_fp8_mtp3 --out results/

Prompt set: 64 seeded prompts (24 chat, 16 code, 12 reasoning, 12 long = 4 x ~4K, 4 x ~8K, 4 x ~16K tokens: python stdlib
source + a question, the Claude-Code-like mix), thinking off, max_tokens 512. The list is interleaved by category, so every
prefix is a mix. A level N sends the first N * per_slot prompts (default 16 per slot: the work per user is the same at every
level and the run time stays about constant); temperature 0 (greedy) and 0.7 (seed = prompt index) are separate runs.
Every run starts with a run salt line (so a repeated run never hits the prefix cache of an earlier run) and a common system
prompt (the shared prefix an agent would reuse).

Metrics per run: aggregate output tok/s = completion tokens / wall time, over the whole run ("wall") and over the steady
part ("steady": from the moment all N slots are busy to the moment the first slot runs dry; each request's tokens are
spread uniformly over [first token, end]); per-request decode tok/s = (completion_tokens - 1) / (t_end - t_first_token);
per-user = mean of that; TTFT p50 / p95 (request start to first content or reasoning delta); request latency p50 / p95.
"""
import argparse
import hashlib
import http.client
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.parse

SYSTEM = ("You are a careful assistant working inside a developer tool. Answer directly and concisely. When you write code, "
          "give a complete, runnable snippet and a one or two sentence explanation. Do not repeat the question.")
MAX_TOKENS = 512

CHAT_TOPICS = [
    "the difference between TCP and UDP", "how a bill becomes law in a parliamentary system", "why the sky is blue",
    "tips for a first marathon", "how sourdough starters work", "the causes of the 2008 financial crisis",
    "how vaccines train the immune system", "the pros and cons of remote work", "how to prepare for a job interview",
    "what a black hole is", "how noise cancelling headphones work", "the history of the printing press",
    "how to learn a new language as an adult", "how to brew good espresso", "what inflation is and who it hurts",
    "how GPS determines your position", "why the Roman empire declined", "how to start composting at home",
    "the main ideas of stoicism", "how a refrigerator works", "how to negotiate a salary offer",
    "what makes a good code review", "how bees communicate", "how to plan a week of meals on a budget",
    "how lithium-ion batteries degrade", "what the Krebs cycle does", "how to write a clear email to a manager",
]
CHAT_FORMS = [
    "Explain {t} to a curious teenager in about 250 words.",
    "Give me a short, practical overview of {t}, as a bulleted list with a one-line takeaway.",
    "Write a friendly 200 word blog introduction about {t}.",
    "What are the three most common misconceptions about {t}? Correct each briefly.",
]
CODE_TASKS = [
    "Write a Python function that merges overlapping intervals in a list of (start, end) tuples.",
    "Write a Rust function that parses a semantic version string like '1.2.3-beta.4' into a struct.",
    "Write a TypeScript debounce function with correct typing and a cancel method.",
    "Implement an LRU cache in Python without using functools or OrderedDict.",
    "Write a SQL query that returns the top 3 customers by revenue for each country from tables customers and orders.",
    "Write a Go worker pool that processes jobs from a channel and returns results in input order.",
    "Write a bash script that finds the 10 largest files under a directory and prints them human readable.",
    "Write a C function that reverses a singly linked list in place and explain its complexity.",
    "Write a Python generator that yields all permutations of a list without using itertools.",
    "Write a JavaScript function that deep-clones objects including Dates, Maps and Sets.",
    "Implement binary search that returns the leftmost index of a target, in Java, with tests.",
    "Write a Python dataclass-based tokenizer for arithmetic expressions and a recursive descent parser for it.",
    "Write a regular expression and Python code that extracts ISO 8601 dates from free text, with tests.",
    "Explain what is wrong with this code and fix it: def f(x, acc=[]): acc.append(x); return acc",
    "Write a C++ template function that computes a running median of a stream using two heaps.",
    "Write a Python asyncio script that fetches 20 URLs with a concurrency limit of 5 and a timeout.",
    "Write a Dockerfile and a short docker-compose.yml for a Flask app with a Redis dependency.",
    "Refactor this into a list comprehension and explain: r=[]\nfor i in range(100):\n    if i%3==0 and i%5!=0:\n        r.append(i*i)",
]
REASONING_FORMS = [
    "A train leaves city A at {a}:00 going {s1} km/h. Another leaves city B, {d} km away, at {b}:00 going {s2} km/h toward A. "
    "At what time do they meet? Show the steps.",
    "A shop sells pens at {p} cents each. If you buy more than {q}, the price drops by {r} percent for the whole order. "
    "How much do {m} pens cost? Reason step by step.",
    "There are {n} people in a room and each shakes hands with every other person once. How many handshakes? "
    "Then, if {k} more people join and shake hands with everyone, how many in total?",
    "A tank holds {v} litres. Pipe A fills it in {ta} hours and pipe B in {tb} hours; a drain empties it in {tc} hours. "
    "With all three open, how long to fill the empty tank? Explain.",
    "Alice is twice as old as Bob was when Alice was as old as Bob is now. The sum of their ages is {sa}. Find both ages "
    "and justify.",
    "Three switches outside a closed room control three bulbs inside. You may enter the room once. How do you determine "
    "which switch controls which bulb? Then give a variant with {n} switches where each bulb has a different wattage.",
    "A recipe needs {a} g flour per {b} people. Scale it for {n} people, then compute the cost if flour is {p} cents per "
    "100 g, and explain each step.",
    "Lisa invests {v} dollars at {r} percent annual interest compounded monthly. What is the balance after {y} years? "
    "Give the formula, the substitution and the result to two decimals.",
]


def reasoning_prompt(rng):
    f = rng.choice(REASONING_FORMS)
    return f.format(a=rng.randint(6, 10), b=rng.randint(7, 12), s1=rng.choice([60, 70, 80, 90]), s2=rng.choice([50, 65, 75, 85]),
                    d=rng.randint(200, 700), p=rng.randint(40, 250), q=rng.randint(5, 20), r=rng.choice([5, 10, 15, 20]),
                    m=rng.randint(21, 80), n=rng.randint(7, 40), k=rng.randint(2, 9), v=rng.randint(500, 5000),
                    ta=rng.randint(2, 6), tb=rng.randint(3, 9), tc=rng.randint(8, 20), sa=rng.randint(40, 120),
                    y=rng.randint(2, 15))


def stdlib_files():
    import sysconfig
    root = sysconfig.get_paths()["stdlib"]
    out = []
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d not in ("site-packages", "test", "tests", "__pycache__", "idlelib", "lib2to3"))
        for f in sorted(fn):
            if f.endswith(".py"):
                p = os.path.join(dp, f)
                if os.path.getsize(p) > 6000:
                    out.append(p)
    return sorted(out)


LONG_Q = [
    "Above is part of a Python source file. Summarise what it does, then list the three functions you consider the most "
    "important and why.",
    "Find two potential bugs or edge cases in the code above and propose a minimal fix for each.",
    "Write a short unit test plan (as a numbered list) for the code above and one concrete pytest example.",
    "Explain how the code above handles errors, and suggest one refactoring to make it easier to maintain.",
]


def build_long(rng, files, target, tok_count):
    """A source excerpt of about `target` tokens (verified with tok_count when given) + one question."""
    path = rng.choice(files)
    text = open(path, encoding="utf-8", errors="replace").read()
    cpt = 3.4  # chars per token, python source (first guess; corrected through tok_count)
    while len(text) < target * cpt * 1.3:  # file too short: append another one
        p2 = rng.choice(files)
        text += "\n\n# ---- " + os.path.basename(p2) + " ----\n" + open(p2, encoding="utf-8", errors="replace").read()
    start = rng.randint(0, max(0, len(text) - int(target * cpt * 1.3)))
    start = text.rfind("\n", 0, start) + 1
    n = int(target * cpt)
    q = rng.choice(LONG_Q)
    for _ in range(8):
        body = text[start:start + n]
        prompt = f"File: {os.path.basename(path)}\n```python\n{body}\n```\n\n{q}"
        if tok_count is None:
            return prompt
        t = tok_count(prompt)
        if abs(t - target) < 0.04 * target:
            return prompt
        n = int(n * target / t)
    return prompt


def make_prompts(seed, tok_count):
    rng = random.Random(seed)
    files = stdlib_files()
    cats = {"chat": [], "code": [], "reason": [], "long": []}
    topics = CHAT_TOPICS[:]
    rng.shuffle(topics)
    for i in range(24):
        cats["chat"].append(rng.choice(CHAT_FORMS).format(t=topics[i % len(topics)]))
    tasks = CODE_TASKS[:]
    rng.shuffle(tasks)
    cats["code"] = tasks[:16]
    for i in range(12):
        cats["reason"].append(reasoning_prompt(rng))
    for tgt in [4096] * 4 + [8192] * 4 + [16000] * 4:
        cats["long"].append(build_long(rng, files, tgt, tok_count))
    # interleave: 24 chat : 16 code : 12 reason : 12 long -> in order by fractional position, so each prefix is a mix
    seq = []
    for c, lst in cats.items():
        rng.shuffle(lst) if c != "long" else None
        for j, p in enumerate(lst):
            seq.append(((j + 0.5) / len(lst), c, p))
    seq.sort(key=lambda x: (x[0], x[1]))
    # spread the long prompts so sizes alternate (4K, 8K, 16K ...) rather than sorted by size
    longs = [s for s in seq if s[1] == "long"]
    order = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
    reordered = iter([longs[k] for k in order])
    seq = [next(reordered) if s[1] == "long" else s for s in seq]
    return [{"idx": i, "cat": c, "prompt": p} for i, (_, c, p) in enumerate(seq)]


def cmd_prompts(a):
    tok = None
    if a.base_url:  # token counts from the endpoint itself: a max_tokens=1 request, usage.prompt_tokens
        u = urllib.parse.urlparse(a.base_url)

        def tok(text):
            c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=300)
            body = {"model": a.model, "max_tokens": 1, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]}
            c.request("POST", u.path.rstrip("/") + "/chat/completions", json.dumps(body), {"content-type": "application/json"})
            r = json.loads(c.getresponse().read())
            return r["usage"]["prompt_tokens"]
    ps = make_prompts(a.seed, tok)
    doc = {"seed": a.seed, "system": SYSTEM, "max_tokens": MAX_TOKENS, "prompts": ps}
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    sha = hashlib.sha256(json.dumps(ps).encode()).hexdigest()[:16]
    print(f"wrote {a.out}: {len(ps)} prompts, sha {sha}")
    for c in ("chat", "code", "reason", "long"):
        print(c, sum(1 for p in ps if p["cat"] == c), end="; ")
    print()
    if tok:
        print("long prompt tokens:", [tok(p["prompt"]) for p in ps if p["cat"] == "long"])


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def one_request(base, model, messages, temp, seed, timeout):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = {"model": model, "messages": messages, "max_tokens": MAX_TOKENS, "temperature": temp, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    if temp > 0:
        body["seed"] = seed
    t0 = time.perf_counter()
    rec = {"t0": t0, "t_first": None, "t_end": None, "completion_tokens": None, "prompt_tokens": None, "finish": None,
           "error": None, "chunks": 0}
    try:
        c.request("POST", u.path.rstrip("/") + "/chat/completions", json.dumps(body), {"content-type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            rec["error"] = f"HTTP {r.status}: {r.read()[:300]!r}"
            return rec
        while True:
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                rec["completion_tokens"] = d["usage"].get("completion_tokens")
                rec["prompt_tokens"] = d["usage"].get("prompt_tokens")
            if d.get("choices"):
                ch = d["choices"][0]
                dl = ch.get("delta", {})
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                    rec["chunks"] += 1
                    if rec["t_first"] is None:
                        rec["t_first"] = time.perf_counter()
                if ch.get("finish_reason"):
                    rec["finish"] = ch["finish_reason"]
        rec["t_end"] = time.perf_counter()
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)
        rec["t_end"] = time.perf_counter()
    finally:
        c.close()
    return rec


def run_level(a, prompts, n, temp, salt):
    total = min(len(prompts), n * a.per_slot)
    work = prompts[:total]
    lock = threading.Lock()
    nxt = [0]
    recs = [None] * total
    sysmsg = {"role": "system", "content": SYSTEM}

    def worker():
        while True:
            with lock:
                i = nxt[0]
                nxt[0] += 1
            if i >= total:
                return
            p = work[i]
            msgs = [sysmsg, {"role": "user", "content": f"[run {salt}]\n{p['prompt']}"}]
            r = one_request(a.base_url, a.model, msgs, temp, 1000 + p["idx"], a.timeout)
            r["idx"], r["cat"] = p["idx"], p["cat"]
            recs[i] = r

    T0 = time.perf_counter()
    th = [threading.Thread(target=worker) for _ in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    T1 = time.perf_counter()
    return recs, T0, T1


def summarize(recs, T0, T1, n):
    ok = [r for r in recs if r and not r["error"] and r["t_first"] and r["completion_tokens"]]
    errs = [r["error"] for r in recs if r and r["error"]]
    toks = sum(r["completion_tokens"] for r in ok)
    wall = T1 - T0
    # steady window: all N slots busy -> first slot runs dry (the end of the earliest-finishing of the last N dispatched)
    byt = sorted(ok, key=lambda r: r["t0"])
    start = max(r["t_first"] for r in byt[:n]) if len(byt) >= n else T0
    tail = byt[-n:] if len(byt) >= n else byt
    stop = min(r["t_end"] for r in tail)
    steady = None
    if stop - start > 1.0:
        acc = 0.0
        for r in ok:
            span = r["t_end"] - r["t_first"]
            if span <= 0:
                continue
            ov = max(0.0, min(stop, r["t_end"]) - max(start, r["t_first"]))
            acc += (r["completion_tokens"] - 1) * ov / span
        steady = acc / (stop - start)
    dec = [(r["completion_tokens"] - 1) / (r["t_end"] - r["t_first"]) for r in ok
           if r["completion_tokens"] > 8 and r["t_end"] > r["t_first"]]
    ttft = [r["t_first"] - r["t0"] for r in ok]
    lat = [r["t_end"] - r["t0"] for r in ok]
    ttft_short = [r["t_first"] - r["t0"] for r in ok if (r["prompt_tokens"] or 0) < 3000]
    ttft_long = [r["t_first"] - r["t0"] for r in ok if (r["prompt_tokens"] or 0) >= 3000]
    return {
        "n_requests": len(recs), "n_ok": len(ok), "errors": errs[:5], "completion_tokens": toks,
        "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in ok), "wall_s": wall,
        "agg_tok_s_wall": toks / wall, "agg_tok_s_steady": steady,
        "per_user_decode_tok_s_mean": statistics.mean(dec) if dec else None,
        "per_user_decode_tok_s_median": statistics.median(dec) if dec else None,
        "per_user_effective_tok_s": statistics.mean([r["completion_tokens"] / (r["t_end"] - r["t0"]) for r in ok]) if ok else None,
        "ttft_p50": pct(ttft, .5), "ttft_p95": pct(ttft, .95),
        "ttft_short_p50": pct(ttft_short, .5), "ttft_short_p95": pct(ttft_short, .95),
        "ttft_long_p50": pct(ttft_long, .5), "ttft_long_p95": pct(ttft_long, .95), "n_long": len(ttft_long),
        "latency_p50": pct(lat, .5), "latency_p95": pct(lat, .95),
        "finish_length": sum(1 for r in ok if r["finish"] == "length"),
    }


def cmd_run(a):
    doc = json.load(open(a.prompts))
    prompts = doc["prompts"]
    os.makedirs(a.out, exist_ok=True)
    sha = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()[:16]
    res = {"label": a.label, "base_url": a.base_url, "model": a.model, "prompts_sha": sha, "per_slot": a.per_slot,
           "max_tokens": MAX_TOKENS, "started": time.strftime("%F %T"), "runs": []}
    # warm-up (not measured): a short and a 1K-ish prompt, also loads cuda graphs / kernels for this path
    for w in (prompts[0], prompts[1]):
        one_request(a.base_url, a.model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "[warmup]\n" + w["prompt"]}],
                    0.0, 1, a.timeout)
    path = os.path.join(a.out, f"{a.label}.json")
    for temp in [float(x) for x in a.temps.split(",")]:
        for n in [int(x) for x in a.levels.split(",")]:
            salt = hashlib.sha1(f"{a.label}-{temp}-{n}-{time.time()}".encode()).hexdigest()[:8]
            recs, T0, T1 = run_level(a, prompts, n, temp, salt)
            s = summarize(recs, T0, T1, n)
            s.update({"concurrency": n, "temperature": temp})
            raw = [{k: (round(v - T0, 4) if k in ("t0", "t_first", "t_end") and v else v) for k, v in r.items()} for r in recs if r]
            res["runs"].append({"summary": s, "requests": raw})
            print(f"[{a.label}] T={temp} N={n}: ok {s['n_ok']}/{s['n_requests']} tok {s['completion_tokens']} wall {s['wall_s']:.0f}s "
                  f"agg {s['agg_tok_s_wall']:.1f} (steady {s['agg_tok_s_steady'] or 0:.1f}) per-user {s['per_user_decode_tok_s_mean'] or 0:.1f} "
                  f"ttft p50/p95 {s['ttft_p50'] or 0:.2f}/{s['ttft_p95'] or 0:.2f} errs {s['errors'][:1]}", flush=True)
            res["finished"] = time.strftime("%F %T")
            json.dump(res, open(path, "w"), indent=1)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prompts")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--base-url", help="endpoint used to count tokens of the long prompts (any engine)")
    p.add_argument("--model", default="qwen4")
    r = sp.add_parser("run")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--prompts", required=True)
    r.add_argument("--levels", default="1,2,4,8")
    r.add_argument("--temps", default="0,0.7")
    r.add_argument("--per-slot", type=int, default=16)
    r.add_argument("--label", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args()
    {"prompts": cmd_prompts, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
