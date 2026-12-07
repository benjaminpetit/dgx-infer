#!/usr/bin/env python3
"""S1 driver (docs/qwen4_dflash_plan.md S1): the 6 Strata prompts + p0..p4, greedy, 256 tokens, one request at a time against
a vLLM server running the DFlash2 drafter with tools/q4m_dflash/vllm_patch applied.  Standard library only (runs on the box host).

  python3 s1_driver.py --base-url http://127.0.0.1:8000 --model Qwen4-35B-A3B --dump-dir /path/dumps/tap_block_input_k3 \
      --out /path/results/tap_block_input_k3.json [--prompts strata128,...] [--n 256]

Prompts (the same definitions as the engine benches; user text through the server's chat template):
  strata128, strata8k   tools/bench/bench.py make_prompt(128 / 8000) after random.seed(1234)   (template default = thinking)
  bench128              tools/eval/spec/spec_e2e.py bench_prompt(128)                          (thinking off)
  chat1, code2          spec_e2e CHAT_Q / CODE_Q                                               (thinking off)
  l8k                   goldens/long/l8k/tokens.json input_ids through /v1/completions (stdlib code + question, thinking off)
  p0..p4                tools/ref_dump_q4m/dump_goldens.py build_prompts (template default); p3 / p4 are cut to <= 1500 / 4500
                        chat-template tokens with the server's /tokenize, as _fit_prose does with the tokenizer
Before each request the case name is written to <dump-dir>/CASE (the dump hook files the round dumps under it); /metrics
(vllm:spec_decode_*) is scraped before and after.  The repo layout under --src (default: three levels above this file) must
contain the files named above.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import http.client
import json
import os
import random
import re
import sys
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
SIX = ["strata128", "bench128", "chat1", "code2", "strata8k", "l8k"]
PS = ["p0", "p1", "p2", "p3", "p4"]
CHAT_Q = {
    "chat1": "Explain, in a friendly way, how photosynthesis works and why leaves change color in autumn.",
}
CODE_Q = {
    "code2": "Write a Rust function that parses a CSV line into fields, handling quoted fields and escaped quotes, with unit tests.",
}


def http_json(base, path, body=None, timeout=900):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    if body is None:
        c.request("GET", path)
    else:
        c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"{path}: HTTP {r.status}: {data[:400]!r}")
    return data


def metrics(base):
    """vllm:spec_decode_* counters: drafts, draft tokens, accepted tokens, accepted per position."""
    try:
        txt = http_json(base, "/metrics", timeout=30).decode()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    out = {"per_pos": {}}
    for line in txt.splitlines():
        if line.startswith("#") or "spec_decode" not in line:
            continue
        m = re.match(r"vllm:spec_decode_(\w+?)(?:_total)?(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        if name == "num_accepted_tokens_per_pos":
            pm = re.search(r'position="(\d+)"', labels)
            if pm:
                out["per_pos"][int(pm.group(1))] = out["per_pos"].get(int(pm.group(1)), 0.0) + val
        else:
            out[name] = out.get(name, 0.0) + val
    return out


def metrics_delta(a, b):
    if "error" in a or "error" in b:
        return {"error": a.get("error") or b.get("error")}
    d = {k: b.get(k, 0.0) - a.get(k, 0.0) for k in set(a) | set(b) if k != "per_pos"}
    d["per_pos"] = {p: b["per_pos"].get(p, 0.0) - a["per_pos"].get(p, 0.0) for p in sorted(set(a["per_pos"]) | set(b["per_pos"]))}
    return d


def load_dump_goldens_consts(src):
    """P1_TEXT, P2_TEXT, _SENTENCES and prose() out of tools/ref_dump_q4m/dump_goldens.py without importing it (it imports torch)."""
    path = os.path.join(src, "tools", "ref_dump_q4m", "dump_goldens.py")
    tree = ast.parse(open(path).read())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("P1_TEXT", "P2_TEXT", "_SENTENCES") for t in node.targets):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "prose":
            keep.append(node)
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)  # noqa: S102 (our own repo file)
    return ns


def fit_prose(base, model, ns, prefix, target):
    """_fit_prose with the server's tokenizer: the longest word prefix whose chat prompt has <= target tokens."""
    words = ns["prose"](target).split(" ")

    def ntok(text):
        d = json.loads(http_json(base, "/tokenize", {"model": model, "messages": [{"role": "user", "content": text}], "add_generation_prompt": True}))
        return int(d.get("count", len(d["tokens"])))

    lo, hi = 1, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ntok(prefix + " ".join(words[:mid])) <= target:
            lo = mid
        else:
            hi = mid - 1
    return prefix + " ".join(words[:lo])


def build_prompts(base, model, src, names):
    sys.path.insert(0, os.path.join(src, "tools", "bench"))
    import bench  # noqa: E402

    ns = load_dump_goldens_consts(src)
    out = {}
    for n in names:
        if n in ("strata128", "strata8k"):
            random.seed(1234)
            out[n] = dict(kind="chat", text=bench.make_prompt(128 if n == "strata128" else 8000), think=None)
        elif n == "bench128":
            rng = random.Random(1234)
            body = " ".join(rng.choices(bench.WORDS, k=128))
            out[n] = dict(kind="chat", text=f"[bench1234] Summarize the following text in two sentences.\n\n{body}", think=False)
        elif n in CHAT_Q or n in CODE_Q:
            out[n] = dict(kind="chat", text={**CHAT_Q, **CODE_Q}[n], think=False)
        elif n == "l8k":
            ids = json.load(open(os.path.join(src, "goldens", "long", "l8k", "tokens.json")))["input_ids"]
            out[n] = dict(kind="ids", ids=[int(x) for x in ids])
        elif n == "p0":
            out[n] = dict(kind="chat", text="Hello", think=None)
        elif n == "p1":
            out[n] = dict(kind="chat", text=ns["P1_TEXT"], think=None)
        elif n == "p2":
            out[n] = dict(kind="chat", text=ns["P2_TEXT"], think=None)
        elif n in ("p3", "p4"):
            out[n] = dict(kind="chat", text=fit_prose(base, model, ns, "Summarize the following text in two sentences.\n\n", 1500 if n == "p3" else 4500), think=None)
        else:
            raise SystemExit(f"unknown prompt {n}")
    return out


def run_one(base, model, p, n):
    if p["kind"] == "ids":
        path, body = "/v1/completions", {"model": model, "prompt": p["ids"], "max_tokens": n, "temperature": 0}
    else:
        body = {"model": model, "messages": [{"role": "user", "content": p["text"]}], "max_tokens": n, "temperature": 0}
        if p.get("think") is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(p["think"])}
        path = "/v1/chat/completions"
    t0 = time.perf_counter()
    d = json.loads(http_json(base, path, body))
    wall = time.perf_counter() - t0
    ch = d["choices"][0]
    text = ch.get("text") if p["kind"] == "ids" else (ch["message"].get("content") or "") + (ch["message"].get("reasoning_content") or ch["message"].get("reasoning") or "")
    return dict(prompt_tokens=d["usage"]["prompt_tokens"], completion_tokens=d["usage"]["completion_tokens"], finish_reason=ch.get("finish_reason"),
                wall_s=wall, text_sha=hashlib.sha256((text or "").encode()).hexdigest()[:16], text_head=(text or "")[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--prompts", default=",".join(SIX + PS))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--src", default=os.path.abspath(os.path.join(HERE, "..", "..")))
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args()
    names = a.prompts.split(",")
    prompts = build_prompts(a.base_url, a.model, a.src, names)
    os.makedirs(a.dump_dir, exist_ok=True)

    def case(name):
        with open(os.path.join(a.dump_dir, "CASE"), "w") as f:
            f.write(name + "\n")

    for _ in range(a.warmup):  # JIT / autotune: its dumps go to the "warmup" case and are ignored
        case("warmup")
        run_one(a.base_url, a.model, dict(kind="chat", text="Name three primary colours.", think=False), 64)
    res = dict(label=a.label, n=a.n, rows=[])
    for name in names:
        case(name)
        m0 = metrics(a.base_url)
        r = run_one(a.base_url, a.model, prompts[name], a.n)
        m1 = metrics(a.base_url)
        r.update(name=name, metrics=metrics_delta(m0, m1))
        res["rows"].append(r)
        md = r["metrics"]
        print(f"[{a.label}] {name}: P={r['prompt_tokens']} gen={r['completion_tokens']} {r['wall_s']:.1f}s drafts={md.get('num_drafts')} "
              f"accepted={md.get('num_accepted_tokens')} per_pos={md.get('per_pos')}", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    case("done")
    res["metrics_total"] = metrics(a.base_url)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
