#!/usr/bin/env python3
"""HTTP benchmark gate: the strata prompts through /v1/chat/completions, streamed, temperature 0.

  python3 tools/bench/http_bench.py --base-url http://127.0.0.1:8000/v1 --prompts strata128,strata8k --n 256 --reps 3 \
      --ref build/ref_ids.json --sbench build/sbench7.json --json build/http7.json

Per request: HTTP decode tok/s = (completion_tokens - 1) / (t_end - t_first) (bench.py definition, t_first = the first content or
reasoning delta), the engine-side tok/s from x-dgxi-debug stats ((completion - 1) / decode_ms), TTFT, and the token ids.
Gate: (a) P and ids == ref_ids; (b) HTTP median >= 0.98 x same-day sbench median; (c) HTTP median >= 0.98 x engine-side median.
Standard library only (runs on the host).
"""
import argparse
import http.client
import json
import os
import random
import statistics
import sys
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402


def prompt_text(name):
    random.seed(1234)
    return bench.make_prompt(128 if name == "strata128" else 8000)


def one(base, model, text, n):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    c.request("POST", u.path.rstrip("/") + "/chat/completions", json.dumps(body),
              {"content-type": "application/json", "x-dgxi-debug": "1"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:500]}")
    t_first = t_end = None
    final = None
    buf = b""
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
        if d.get("choices"):
            delta = d["choices"][0].get("delta", {})
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_end = now
        if d.get("usage"):
            final = d
    c.close()
    del buf
    u_ = final["usage"]
    st = final["dgxi"]["stats"]
    ct = u_["completion_tokens"]
    http_tps = (ct - 1) / (t_end - t_first) if t_end and t_first and t_end > t_first else 0.0
    eng_tps = (st["completion_tokens"] - 1) / st["decode_ms"] * 1000 if st.get("decode_ms") else 0.0
    return {"P": u_["prompt_tokens"], "completion": ct, "http_tps": http_tps, "engine_tps": eng_tps,
            "ttft_s": t_first - t0, "engine_ttft_ms": st.get("ttft_ms"), "ids": final["dgxi"]["token_ids"],
            "tok_per_cycle": st["emitted"] / st["cycles"] if st.get("cycles") else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--prompts", default="strata128,strata8k")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ref", default="build/ref_ids.json")
    ap.add_argument("--sbench", default="", help="same-day sbench JSON (rows with prompt / K auto / tok_s)")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    ref = json.load(open(a.ref))["prompts"] if a.ref and os.path.exists(a.ref) else {}
    sb = {}
    if a.sbench and os.path.exists(a.sbench):
        for row in json.load(open(a.sbench))["rows"]:
            if row["K"] == "auto" and row.get("temperature", 0) == 0:
                sb[row["prompt"]] = row["tok_s"]
    one(a.base_url, a.model, "warm-up: say hi", 16)
    res = {"rows": []}
    ok_all = True
    for nm in a.prompts.split(","):
        text = prompt_text(nm)
        runs = [one(a.base_url, a.model, text, a.n) for _ in range(a.reps)]
        h = statistics.median(r["http_tps"] for r in runs)
        e = statistics.median(r["engine_tps"] for r in runs)
        ttft = statistics.median(r["ttft_s"] for r in runs)
        rf = ref.get(nm)
        ident = all(r["ids"] == rf["ids"] and r["P"] == rf["P"] for r in runs) if rf else None
        g_a = bool(ident)
        g_b = (h >= 0.98 * sb[nm]) if nm in sb else None
        g_c = h >= 0.98 * e
        ok = g_a and g_c and g_b is not False
        ok_all &= ok
        row = {"prompt": nm, "P": runs[0]["P"], "completion": runs[0]["completion"], "http_tps": h, "engine_tps": e,
               "sbench_tps": sb.get(nm), "ttft_s": ttft, "engine_ttft_ms": statistics.median(r["engine_ttft_ms"] for r in runs),
               "tok_per_cycle": runs[0]["tok_per_cycle"], "identical": ident, "gate_a": g_a, "gate_b": g_b, "gate_c": g_c,
               "runs": [{k: v for k, v in r.items() if k != "ids"} for r in runs]}
        res["rows"].append(row)
        print(f"[{nm}] P={row['P']} n={row['completion']} HTTP {h:.2f} tok/s | engine {e:.2f} | sbench {sb.get(nm)} | "
              f"TTFT {ttft * 1000:.0f} ms (engine {row['engine_ttft_ms']:.0f}) | identical={ident} | "
              f"gate a={g_a} b={g_b} c={g_c} ({h / e:.4f} of engine" + (f", {h / sb[nm]:.4f} of sbench)" if nm in sb else ")"),
              flush=True)
    res["pass"] = ok_all
    print("http_bench gate:", "PASS" if ok_all else "FAIL")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
