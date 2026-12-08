#!/usr/bin/env python3
"""Exactness probe of the PLD shadow: greedy HTTP dumps (generated token ids via x-dgxi-debug) of a few prompts; run it against a server with
DGXI_PLD_SHADOW=1 and against one without, then `pld_exact.py cmp a.json b.json`. usage: pld_exact.py dump --base URL --repo DIR --out F.json | cmp A B"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pld_edit_tasks as T  # noqa: E402

CHAT = [{"role": "user", "content": "Write a short Python function that merges two sorted lists, and explain its complexity in two sentences."}]
CASES = [("edit_textwrap.py", "greedy_nothink", 500), ("write_sched.py", "greedy_nothink", 500), ("edit_session_conc.cpp", "greedy_nothink", 400),
         ("write_netrc.py", "greedy_think", 600), ("chat", "greedy_nothink", 300), ("chat", "greedy_think", 400)]


def dump(a):
    tasks = {t["id"]: t for t in T.build_tasks(a.repo)}
    out = {}
    cases = CASES
    if a.all:  # PLD1: every edit task (first turn: the file is in the prompt, the model re-emits parts of it), thinking off / on, plus the chat cases
        cases = [(tid, c, n) for tid in tasks for c, n in (("greedy_nothink", 500), ("greedy_think", 700))] + [c for c in CASES if c[0] == "chat"]
    for name, cfg, n in cases:
        samp, think = T.CONFIGS[cfg]
        msgs = tasks[name]["messages"] if name != "chat" else CHAT
        body = {"model": "m", "messages": msgs, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": think}}
        if name != "chat":
            body["tools"] = T.TOOLS
        st, d = T.post(a.base, body, {"x-dgxi-debug": "1"})
        assert st == 200, d
        out[f"{name}/{cfg}"] = {"ids": d["dgxi"]["token_ids"], "finish": d["choices"][0]["finish_reason"], "n": len(d["dgxi"]["token_ids"]),
                                "pld": d["dgxi"]["stats"].get("pld"), "decode_ms": d["dgxi"]["stats"].get("decode_ms"),
                                "completion_tokens": d["dgxi"]["stats"].get("completion_tokens")}
        print(name, cfg, out[f"{name}/{cfg}"]["n"], out[f"{name}/{cfg}"]["finish"], flush=True)
    json.dump(out, open(a.out, "w"))


def cmp(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    ok = True
    for k in A:
        same = A[k]["ids"] == B[k]["ids"]
        ok &= same
        print(("SAME " if same else "DIFF ") + k, A[k]["n"], B[k]["n"])
    print("ALL IDENTICAL" if ok else "MISMATCH")
    # PLD1: decode speed of the same (identical) requests, B against A: tokens / decode_ms summed per group (all, thinking off, thinking on)
    for grp, sel in (("all", lambda k: True), ("nothink", lambda k: k.endswith("nothink")), ("think", lambda k: k.endswith("_think"))):
        ks = [k for k in A if sel(k) and A[k].get("decode_ms") and B[k].get("decode_ms")]
        if ks:
            ta = sum(A[k]["completion_tokens"] for k in ks) / sum(A[k]["decode_ms"] for k in ks) * 1000
            tb = sum(B[k]["completion_tokens"] for k in ks) / sum(B[k]["decode_ms"] for k in ks) * 1000
            gains = sorted(B[k]["decode_ms"] and A[k]["decode_ms"] / B[k]["decode_ms"] - 1 for k in ks)
            print(f"decode speed {grp}: A {ta:.1f} tok/s, B {tb:.1f} tok/s, B/A {100 * (tb / ta - 1):+.1f} % over {len(ks)} requests (per-request median {100 * gains[len(gains) // 2]:+.1f} %)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.argv[1] == "cmp":
        cmp(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--base", default="http://127.0.0.1:8001")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--all", action="store_true")
    dump(ap.parse_args())
