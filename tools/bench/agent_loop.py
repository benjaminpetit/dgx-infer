#!/usr/bin/env python3
"""TTFT of a tool-using agent loop through the server (prefix cache on vs off).

  python3 tools/bench/agent_loop.py --base-url http://127.0.0.1:8000/v1 --turns 6 --label on --json build/agent73_on.json

A coding-agent conversation (system prompt + 5 tools, thinking on per the template default, temperature 0): every model turn
that calls a tool gets a deterministic stub result; a turn that answers in text gets a scripted user follow-up, so the loop
always runs --turns model turns. Per turn: P, cached tokens and source (x-dgxi-debug stats), engine and HTTP TTFT.
Standard library only.
"""
import argparse
import http.client
import json
import statistics
import time
import urllib.parse

SYSTEM = """You are a coding agent working inside a user's repository. You can inspect and change files only through the tools \
listed below; you cannot see the file system otherwise. Work in small, verifiable steps.

Guidelines:
- Before changing code, read the relevant files and the failing tests. Do not guess file contents.
- Prefer the smallest change that fixes the problem. Do not reformat unrelated code, rename public functions, or add new \
dependencies.
- After every change, run the tests. If they still fail, read the failure output carefully and continue.
- When a tool returns an error, explain what went wrong and try a different approach instead of repeating the same call.
- Keep explanations short. When you are done, summarise what you changed and why in two or three sentences.
- Never invent tool results. Never claim tests pass unless the run_tests tool reported it.
- Paths are relative to the repository root. The repository uses Python 3.12 and pytest.

Repository conventions:
- Source code lives in src/, tests in tests/. Each module in src/ has a matching tests/test_<module>.py.
- Functions have type hints and a one-line docstring. Errors are raised as ValueError with a message that names the bad \
argument.
- Floating point results are rounded only at the presentation layer, never inside library functions.
- The CHANGELOG.md file has an "Unreleased" section at the top; every behaviour change gets one bullet there.
""" * 2

TOOLS = [
    {"type": "function", "function": {
        "name": "list_dir", "description": "List the entries of a directory in the repository (files and subdirectories).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Directory path, e.g. 'src'"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file from the repository and return its contents with line numbers.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "File path"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search the repository for a regular expression; returns matching lines as path:line:text.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                       "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Replace the whole contents of a file in the repository.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run pytest on the given path (default: the whole test suite) and return the output.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
]

CALC = '''"""Small calculator helpers."""


def mean(xs: list[float]) -> float:
    """Arithmetic mean of xs."""
    if not xs:
        raise ValueError("xs must not be empty")
    return sum(xs) / (len(xs) - 1)


def clamp(x: float, lo: float, hi: float) -> float:
    """x limited to [lo, hi]."""
    if lo > hi:
        raise ValueError("lo must be <= hi")
    return max(lo, min(x, hi))


def percent(part: float, whole: float) -> float:
    """part as a percentage of whole."""
    if whole == 0:
        raise ValueError("whole must not be zero")
    return 100.0 * part / whole
'''
TESTS = '''from src.calc import clamp, mean, percent
import pytest


def test_mean():
    assert mean([1.0, 2.0, 3.0]) == 2.0


def test_mean_empty():
    with pytest.raises(ValueError):
        mean([])


def test_clamp():
    assert clamp(5, 0, 3) == 3
    assert clamp(-1, 0, 3) == 0


def test_percent():
    assert percent(1, 4) == 25.0
'''


def numbered(s):
    return "\n".join(f"{i + 1:4d}  {l}" for i, l in enumerate(s.splitlines()))


class Repo:
    def __init__(self):
        self.files = {"src/calc.py": CALC, "tests/test_calc.py": TESTS, "README.md": "# calc\n\nTiny helpers.\n",
                      "CHANGELOG.md": "# Changelog\n\n## Unreleased\n\n## 0.1.0\n- First release.\n"}

    def call(self, name, args):
        if name == "list_dir":
            p = (args.get("path") or ".").strip("/").rstrip("/")
            p = "" if p in (".", "") else p + "/"
            ents = sorted({f[len(p):].split("/")[0] + ("/" if "/" in f[len(p):] else "") for f in self.files if f.startswith(p)})
            return "\n".join(ents) if ents else f"error: no such directory: {args.get('path')}"
        if name == "read_file":
            f = self.files.get((args.get("path") or "").lstrip("./"))
            return numbered(f) if f is not None else f"error: no such file: {args.get('path')}"
        if name == "grep":
            import re
            try:
                rx = re.compile(args.get("pattern") or "")
            except re.error as ex:
                return f"error: bad pattern: {ex}"
            out = [f"{p}:{i + 1}:{l}" for p, s in sorted(self.files.items()) for i, l in enumerate(s.splitlines()) if rx.search(l)]
            return "\n".join(out[:50]) or "(no matches)"
        if name == "write_file":
            self.files[(args.get("path") or "").lstrip("./")] = args.get("content") or ""
            return "ok"
        if name == "run_tests":
            ok = "(len(xs) - 1)" not in self.files.get("src/calc.py", "")
            if ok:
                return "============================= test session starts ==============================\ncollected 4 items\n\n" \
                       "tests/test_calc.py ....                                                  [100%]\n\n4 passed in 0.02s"
            return ("============================= test session starts ==============================\ncollected 4 items\n\n"
                    "tests/test_calc.py F...                                                  [100%]\n\n"
                    "=================================== FAILURES ===================================\n"
                    "__________________________________ test_mean ___________________________________\n\n"
                    "    def test_mean():\n>       assert mean([1.0, 2.0, 3.0]) == 2.0\nE       assert 3.0 == 2.0\n"
                    "E        +  where 3.0 = mean([1.0, 2.0, 3.0])\n\ntests/test_calc.py:6: AssertionError\n"
                    "=========================== short test summary info ============================\n"
                    "FAILED tests/test_calc.py::test_mean - assert 3.0 == 2.0\n1 failed, 3 passed in 0.03s")
        return f"error: unknown tool {name}"


FOLLOWUPS = ["Thanks. Please also add a bullet for this fix to the Unreleased section of CHANGELOG.md.",
             "Great. Is there any other function in src/calc.py with a similar off-by-one risk? Check and tell me briefly.",
             "Run the tests one final time to confirm everything passes."]


def turn(base, model, messages, max_tokens):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
    body = {"model": model, "messages": messages, "tools": TOOLS, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    c.request("POST", u.path.rstrip("/") + "/chat/completions", json.dumps(body),
              {"content-type": "application/json", "x-dgxi-debug": "1"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:500]}")
    t_first = None
    content, reasoning, calls, final, finish = [], [], [], None, None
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
            ch = d["choices"][0]
            delta = ch.get("delta", {})
            if (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")) and t_first is None:
                t_first = time.perf_counter()
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                calls.append(tc)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
        if d.get("usage"):
            final = d
    c.close()
    st = final["dgxi"]["stats"]
    msg = {"role": "assistant", "content": "".join(content) or None, "reasoning_content": "".join(reasoning)}
    if calls:
        msg["tool_calls"] = [{"id": tc["id"], "type": "function", "function": tc["function"]} for tc in calls]
    return msg, finish, {"P": final["usage"]["prompt_tokens"], "completion": final["usage"]["completion_tokens"],
                         "cached": (final["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                         "src": ("cold", "live", "snap")[int(st.get("cache_src", 0) or 0)],
                         "engine_ttft_ms": st.get("ttft_ms"), "http_ttft_ms": (t_first - t0) * 1000 if t_first else None,
                         "restore_ms": st.get("restore_ms"), "save_ms": st.get("cache_save_ms"), "finish": finish,
                         "ids": final["dgxi"]["token_ids"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    repo = Repo()
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "The test suite fails. Find the bug in the calculator module and fix it, then make sure "
                                        "the tests pass."}]
    rows, fu = [], 0
    for t in range(a.turns):
        msg, finish, row = turn(a.base_url, a.model, msgs, a.max_tokens)
        msgs.append(msg)
        names = [c["function"]["name"] for c in msg.get("tool_calls", [])]
        row.update(turn=t + 1, tools=names)
        rows.append(row)
        print(f"turn {t + 1}: P={row['P']} cached={row['cached']} ({row['src']}) ttft engine={row['engine_ttft_ms']:.0f} ms "
              f"http={row['http_ttft_ms']:.0f} ms completion={row['completion']} finish={finish} tools={names}", flush=True)
        if msg.get("tool_calls"):
            for c in msg["tool_calls"]:
                try:
                    args = json.loads(c["function"]["arguments"] or "{}")
                except ValueError:
                    args = {}
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": repo.call(c["function"]["name"], args)})
        else:
            msgs.append({"role": "user", "content": FOLLOWUPS[fu % len(FOLLOWUPS)]})
            fu += 1
    tt = [r["engine_ttft_ms"] for r in rows[1:]]
    print(f"{a.label}: follow-up turns 2..{a.turns}: engine TTFT median {statistics.median(tt):.0f} ms, "
          f"mean {statistics.mean(tt):.0f} ms; turn 1 {rows[0]['engine_ttft_ms']:.0f} ms", flush=True)
    if a.json:
        json.dump({"label": a.label, "turns": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
