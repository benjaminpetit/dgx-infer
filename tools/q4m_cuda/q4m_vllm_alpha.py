#!/usr/bin/env python3
"""vLLM qwen4 image: MTP acceptance counters per prompt (greedy). Stat logging is on in `vllm serve` (the Q1 offline LLM path ran with it disabled);
the counters are read from /metrics before and after every request (vllm:spec_decode_*), the log lines carry the same numbers.
Stdlib only. usage: q4m_vllm_alpha.py --prompts FILE --out FILE [--port 8100] [--n 256] [--names p0,p1,...]"""
import argparse
import json
import re
import time
import urllib.request


def scrape(port):
    txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    d = {}
    for line in txt.splitlines():
        if line.startswith("#") or "spec_decode" not in line:
            continue
        m = re.match(r"([^\s{]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if not m:
            continue
        name, lab, val = m.group(1), m.group(2) or "", float(m.group(3))
        d[name + lab] = val
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--names", default="")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    prompts = json.load(open(a.prompts))
    names = a.names.split(",") if a.names else list(prompts)
    res = {"tag": a.tag, "n": a.n, "rows": {}}
    # warm-up request (graph capture / autotune), not counted
    body = json.dumps({"model": a.model, "prompt": prompts[names[0]][:64], "max_tokens": 16, "temperature": 0}).encode()
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/completions", data=body, headers={"Content-Type": "application/json"}), timeout=1200).read()
    for nm in names:
        before = scrape(a.port)
        body = json.dumps({"model": a.model, "prompt": prompts[nm], "max_tokens": a.n, "temperature": 0, "stop_token_ids": [248046, 248044]}).encode()
        t0 = time.time()
        r = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/completions", data=body,
                                                                    headers={"Content-Type": "application/json"}), timeout=1800).read())
        dt = time.time() - t0
        time.sleep(1.0)
        after = scrape(a.port)
        delta = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
        drafts = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_draft_tokens_total"))
        acc = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_accepted_tokens_total"))
        pos = {}
        for k, v in delta.items():
            m = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos_total\{.*position="(\d+)"', k)
            if m:
                pos[int(m.group(1))] = v
        nd = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_drafts_total"))
        row = dict(prompt_tokens=len(prompts[nm]), completion_tokens=r["usage"]["completion_tokens"], seconds=dt, drafts=drafts, accepted=acc, num_drafts=nd,
                   accepted_per_pos={str(k): pos[k] for k in sorted(pos)},
                   per_pos_rate={str(k): (pos[k] / nd if nd else 0.0) for k in sorted(pos)}, text_head=r["choices"][0]["text"][:80],
                   raw={k: v for k, v in delta.items() if v})
        res["rows"][nm] = row
        print(nm, {k: row[k] for k in ("prompt_tokens", "completion_tokens", "drafts", "accepted", "num_drafts", "per_pos_rate")}, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
