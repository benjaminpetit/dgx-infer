#!/usr/bin/env python3
"""Client of the HTTP profiling run (prof_http.sh): waits for /health, sends one warm-up request and one measured request (non-streaming chat
completion, x-dgxi-debug: 1), then calls --hook before / after the measured request (the nsys start / stop commands). Prints the wall clock of
the request and the server's debug stats. usage: prof_http_client.py --port 8000 --before 'cmd' --after 'cmd' [--n 192]"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request


def post(port, body, debug=True):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-dgxi-debug": "1" if debug else "0"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        raw = r.read()
        hdr = dict(r.headers)
    return time.time() - t0, json.loads(raw), hdr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--before", default="")
    ap.add_argument("--after", default="")
    ap.add_argument("--wait", type=int, default=900)
    a = ap.parse_args()
    t0 = time.time()
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3) as r:
                if r.status == 200 and b"ok" in r.read():
                    break
        except Exception:  # noqa: BLE001
            pass
        if time.time() - t0 > a.wait:
            print("server did not become healthy", flush=True)
            sys.exit(2)
        time.sleep(2)
    print(f"healthy after {time.time() - t0:.0f} s", flush=True)
    body = {"model": "x", "max_tokens": a.n, "temperature": 0,
            "messages": [{"role": "user", "content": "Write a Rust function that parses a CSV line into fields, handling quoted fields and escaped quotes, with unit tests."}],
            "chat_template_kwargs": {"enable_thinking": False}}
    for i in range(2):  # warm-up: graph captures of the speculative path, caches
        dt, js, hdr = post(a.port, dict(body, max_tokens=64))
        print(f"warm-up {i}: {dt * 1000:.0f} ms, usage {js.get('usage')}", flush=True)
    if a.before:
        subprocess.run(a.before, shell=True, check=False)
        time.sleep(1.0)
    dt, js, hdr = post(a.port, body)
    if a.after:
        subprocess.run(a.after, shell=True, check=False)
    print(f"MEASURED request: {dt * 1000:.1f} ms wall, usage {js.get('usage')}", flush=True)
    dbg = {k: v for k, v in hdr.items() if "dgxi" in k.lower()}
    print("debug headers:", json.dumps(dbg)[:2000], flush=True)
    print("debug body:", json.dumps({k: v for k, v in js.items() if "dgxi" in k.lower() or "debug" in k.lower()})[:2000], flush=True)
    print("text:", js["choices"][0]["message"].get("content", "")[:120].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
