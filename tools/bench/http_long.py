#!/usr/bin/env python3
"""Long-context checks through HTTP, next to the running server:

  tools/server/run_cpu.sh tools/bench/http_long.py --base-url http://127.0.0.1:8000 \
      --checks overhead,count,long,followup,pings,cancel,overflow --json /src/build/p8_7_long.json

Every prompt is synthesized (the container's Python stdlib sources, a synthetic agent system prompt and tool list, as in
tools/eval/server/cache_long.py); no captured traffic. Requests go to /v1/messages (Claude Code's API), streamed, greedy,
thinking off, with x-dgxi-debug for the engine-side stats. A random nonce at the start of the system prompt keeps the
"cold" requests cold (no prefix shared with earlier requests).

  overhead  request-side cost in this process (server code, no engine): JSON parse, conversion, template render, encode,
            snap points, for Anthropic bodies of 32K / 64K / 128K tokens. Target <= 150 ms at 128K (8.7.4).
  count     /v1/messages/count_tokens wall time at 100K and 128K (and == the P the engine sees).
  long      cold 64K and 128K requests end to end: HTTP / engine TTFT, decode tok/s (HTTP and engine), completion.
  followup  a 100K-token conversation, then its next turn with a ~1K-token user message: cached TTFT (engine <= 1.0 s;
            HTTP <= 1.0 s + the measured request overhead at that size).
  pings     the SSE events of a cold 128K stream (Anthropic) and a cold 64K stream (OpenAI chat): message_start / the first
            chunk at once, then a keep-alive at least every 15 s until the first token.
  cancel    a cold 128K stream closed by the client after 10 s; the next request must not wait for the prefill to finish.
  overflow  a prompt one token over the limit: Anthropic 400 `prompt is too long: P tokens > max_seq-1 maximum` (Claude Code's
            pattern), OpenAI 400 `context_length_exceeded`; P = max_seq - 1 + 1 exactly, measured with count_tokens.
"""
import argparse
import asyncio
import glob
import http.client
import json
import os
import random
import re
import statistics
import string
import sys
import time
import urllib.parse

RES = {"checks": [], "notes": []}
FAILS = []
CC_PATTERN = re.compile(r"^prompt is too long: \d+ tokens > \d+ maximum$")  # Claude Code 2.1.334, first-party envelope check

SYS_MAIN = ("You are an interactive command-line coding agent. You help the user with software engineering tasks in their "
            "repository: reading and searching code, editing files, running commands and tests, and explaining what you "
            "found. Be concise. Prefer small, verifiable steps. Never invent file contents; read the file first. When you "
            "run a command, explain why. When a test fails, read the failure before changing code. Keep the user's style "
            "and conventions. Do not add comments that restate the code. Ask before destructive operations. ") * 12
TOOLS = [{"name": n, "description": d * 6,
          "input_schema": {"type": "object", "properties": {k: {"type": "string", "description": f"The {k}."} for k in ps},
                           "required": list(ps[:1])}}
         for n, d, ps in (
             ("Read", "Reads a file from the local filesystem and returns its lines with line numbers. ", ["file_path", "offset"]),
             ("Edit", "Performs an exact string replacement in a file; the old string must be unique. ", ["file_path", "old", "new"]),
             ("Bash", "Executes a shell command and returns its output, with an optional timeout. ", ["command", "timeout"]),
             ("Grep", "Searches file contents with a regular expression and lists the matching lines. ", ["pattern", "path"]),
             ("Glob", "Finds files by name pattern, sorted by modification time. ", ["pattern", "path"]),
             ("Write", "Writes a file to the local filesystem, replacing any existing content. ", ["file_path", "content"]))]
QUESTION = "\n\nExplain what the first module above does, function by function, in detail."


def record(name, ok, **info):
    RES["checks"].append(dict(name=name, ok=bool(ok), **info))
    if not ok:
        FAILS.append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {json.dumps(info)[:600]}", flush=True)


def note(name, **info):
    RES["notes"].append(dict(name=name, **info))
    print(f"[note] {name} {json.dumps(info)[:800]}", flush=True)


class Text:
    """Token-sized slices of the container's Python stdlib sources (as cache_long.Text)."""

    def __init__(self, tok):
        self.tok = tok
        self.files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))

    def doc(self, n, start=0):
        parts, tot, i = [], 0, start
        while tot < n + 64:
            f = self.files[i % len(self.files)]
            i += 1
            try:
                t = f"# ---- {os.path.basename(f)}\n" + open(f, encoding="utf-8", errors="replace").read() + "\n"
            except OSError:
                continue
            parts.append(t)
            tot += len(t) // 3  # rough; trimmed exactly below
        ids = self.tok.encode("".join(parts))
        while len(ids) < n:
            ids += self.tok.encode(open(self.files[i % len(self.files)], errors="replace").read())
            i += 1
        return self.tok.decode(ids[:n])


def nonce():
    return "[session " + "".join(random.choices(string.ascii_lowercase, k=12)) + "]\n"


def body(system, messages, max_tokens=256, stream=True, tools=True):
    b = {"model": "qwen", "max_tokens": max_tokens, "system": system, "messages": messages, "temperature": 0,
         "thinking": {"type": "disabled"}, "stream": stream}
    if tools:
        b["tools"] = TOOLS
    return b


class Client:
    def __init__(self, base):
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port or 80

    def conn(self, timeout=1800):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def post(self, path, obj, headers=None):
        c = self.conn()
        t0 = time.perf_counter()
        c.request("POST", path, json.dumps(obj), {"content-type": "application/json", **(headers or {})})
        r = c.getresponse()
        data = r.read()
        dt = time.perf_counter() - t0
        c.close()
        try:
            return r.status, json.loads(data), dt
        except ValueError:
            return r.status, data.decode(), dt

    def get(self, path):
        c = self.conn(30)
        c.request("GET", path)
        r = c.getresponse()
        d = json.loads(r.read())
        c.close()
        return d

    def count(self, b):
        st, d, dt = self.post("/v1/messages/count_tokens", {k: v for k, v in b.items() if k not in ("stream", "max_tokens",
                                                                                                    "temperature")})
        assert st == 200, (st, d)
        return d["input_tokens"], dt

    def stream(self, path, obj, close_after_s=None):
        """-> dict: events [(t, name)], t_first (first content), t_end, final debug info, text. t is relative to the send."""
        c = self.conn()
        t0 = time.perf_counter()
        c.request("POST", path, json.dumps(obj), {"content-type": "application/json", "x-dgxi-debug": "1"})
        r = c.getresponse()
        out = {"status": r.status, "events": [], "t_first": None, "t_end": None, "dgxi": None, "text": "", "usage": None}
        if r.status != 200:
            out["error"] = json.loads(r.read())
            c.close()
            return out
        name = None
        while True:
            if close_after_s is not None and time.perf_counter() - t0 > close_after_s:
                c.sock.close()  # client goes away mid-prefill
                out["closed_at"] = time.perf_counter() - t0
                break
            line = r.readline()
            if not line:
                break
            now = time.perf_counter() - t0
            line = line.decode().rstrip("\n")
            if line.startswith(":"):
                out["events"].append((now, "comment"))
                continue
            if line.startswith("event: "):
                name = line[7:]
                continue
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                out["events"].append((now, "[DONE]"))
                break
            d = json.loads(data)
            ev = name or d.get("object", "data")
            out["events"].append((now, ev))
            name = None
            txt = ""
            if ev == "content_block_delta":
                dl = d["delta"]
                txt = dl.get("text") or dl.get("thinking") or dl.get("partial_json") or ""
            elif d.get("choices"):
                dl = d["choices"][0].get("delta", {})
                txt = dl.get("content") or dl.get("reasoning_content") or ""
            if txt:
                out["text"] += txt
                if out["t_first"] is None:
                    out["t_first"] = now
                out["t_end"] = now
            if ev == "message_delta":
                out["dgxi"] = d.get("dgxi")
                out["usage"] = d.get("usage")
            if d.get("usage") and "dgxi" in d:
                out["dgxi"] = d["dgxi"]
                out["usage"] = d["usage"]
            if ev == "message_stop":
                break
        c.close()
        return out


def summarize(o):
    st = (o.get("dgxi") or {}).get("stats", {})
    n = st.get("completion_tokens", 0)
    http_tps = (n - 1) / (o["t_end"] - o["t_first"]) if o["t_first"] and o["t_end"] and o["t_end"] > o["t_first"] else 0
    eng_tps = (n - 1) / st["decode_ms"] * 1000 if st.get("decode_ms") else 0
    return dict(P=st.get("prompt_tokens"), cached=st.get("cached_tokens"), src=st.get("cache_src"),
                completion=n, http_ttft_ms=round(o["t_first"] * 1000, 1) if o["t_first"] else None,
                engine_ttft_ms=round(st.get("ttft_ms", 0), 1), queue_ms=round(st.get("queue_ms", 0), 1),
                http_overhead_ms=round(o["t_first"] * 1000 - st.get("ttft_ms", 0), 1) if o["t_first"] else None,
                http_tps=round(http_tps, 2), engine_tps=round(eng_tps, 2),
                tok_per_cycle=round(st["emitted"] / st["cycles"], 2) if st.get("cycles") else None)


def sized(cl, text, P_target, start, sysm, max_tokens=256, tools=True, tol=0):
    """An Anthropic body whose prompt has P_target tokens (count_tokens-measured, then adjusted to the exact size; the
    re-tokenization at the cut can move by a token, hence the single-step tail)."""
    probe = body(sysm, [{"role": "user", "content": "x" + QUESTION}], max_tokens, tools=tools)
    base, _ = cl.count(probe)
    n = P_target - base + 1
    P = None
    for i in range(12):
        b = body(sysm, [{"role": "user", "content": text.doc(n, start=start) + QUESTION}], max_tokens, tools=tools)
        P, _ = cl.count(b)
        if P == P_target:
            return b, P
        n += (P_target - P) if i < 4 else (1 if P < P_target else -1)
    if tol and abs(P - P_target) <= tol:  # 8.9a: a re-tokenization at the cut that alternates around the target
        return b, P
    raise RuntimeError(f"could not size a prompt to {P_target} tokens (last {P})")


# ------------------------------------------------------------------------------------------------ checks
def c_overhead(a, tok, text):
    """Server request path (anthropic_api._prompt: convert, render, encode_chat) on a Claude Code-shaped body (system + tools +
    a history of Read calls and results). Two cases per size: cold (the per-message encode cache empty) and follow-up (the
    cache holds the previous request, i.e. this body without its last two messages, as for a client's next turn)."""
    from server import anthropic_api
    from server.config import ServerConfig, load_model_defaults
    from server.convert import anthropic_tool_spec
    from server.gen import snap_points
    from server.model_select import make_template

    cfg = load_model_defaults(ServerConfig(model=a.model))
    tmpl = make_template(a.model, tok)
    im = tok.token_to_id("<|im_start|>")
    rows = []
    for P_t in (32000, 64000, 128000):
        per = 4000
        nturn = max(1, (P_t - 4500) // (per + 40))
        msgs = [{"role": "user", "content": "Read the modules and review them."}]
        for k in range(nturn):
            msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"toolu_{k}", "name": "Read",
                                                          "input": {"file_path": f"/repo/m{k}.py"}}]})
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_{k}",
                                                      "content": text.doc(per, start=7 * k)}]})
        msgs.append({"role": "assistant", "content": "I read them."})
        msgs.append({"role": "user", "content": "Now summarise the risks."})
        full = body(SYS_MAIN, msgs, 256)
        prev = body(SYS_MAIN, msgs[:-2], 256)
        raw, raw_prev = json.dumps(full).encode(), json.dumps(prev).encode()
        row = {"body_bytes": len(raw), "messages": len(msgs)}
        for case in ("cold", "followup"):
            ts = {"json": [], "prompt": [], "snap": [], "total": []}
            for _ in range(a.reps + 1):
                if hasattr(tok, "_seg"):  # empty the per-message encode cache
                    tok._seg.clear()
                    tok._seg_tokens = 0
                if case == "followup":
                    bp = json.loads(raw_prev)
                    asyncio.run(anthropic_api._prompt(cfg, tmpl, bp, anthropic_tool_spec(bp)))  # H1/C8: _prompt is a coroutine
                t0 = time.perf_counter()
                b = json.loads(raw)
                t1 = time.perf_counter()
                _, ids, _ = asyncio.run(anthropic_api._prompt(cfg, tmpl, b, anthropic_tool_spec(b)))
                t2 = time.perf_counter()
                snap_points(ids, im)
                t3 = time.perf_counter()
                for kk, v in zip(ts, (t1 - t0, t2 - t1, t3 - t2, t3 - t0)):
                    ts[kk].append(v * 1000)
            row["P"] = len(ids)
            row["ids_equal_plain_encode"] = ids == tok.encode(_render(tmpl, b))
            row[case] = {k: round(statistics.median(v[1:]), 1) for k, v in ts.items()}
        # the uncached single-call encode, for reference
        txt = _render(tmpl, full)
        dts = []
        for _ in range(3):
            t0 = time.perf_counter()
            tok.encode(txt)
            dts.append((time.perf_counter() - t0) * 1000)
        row["plain_encode_ms"] = round(statistics.median(dts), 1)
        rows.append(row)
        note(f"request overhead at {P_t}", **row)
    r128 = rows[-1]
    RES["overhead"] = rows
    record("8.7.4 request-side overhead at 128K <= 150 ms (JSON + convert + render + encode + snap points), cold and "
           "follow-up; ids == plain encode", max(r128["cold"]["total"], r128["followup"]["total"]) <= 150 and
           all(r["ids_equal_plain_encode"] for r in rows), **r128)
    return rows


def _render(tmpl, b):
    from server.convert import anthropic_messages, anthropic_tool_spec
    messages, _ = anthropic_messages(b)
    return tmpl.render(messages, tools=anthropic_tool_spec(b).tools, add_generation_prompt=True, enable_thinking=False)


def c_count(a, cl, text):
    rows = []
    for P_t in (100000, 128000):
        b, P = sized(cl, text, P_t, start=40, sysm=nonce() + SYS_MAIN)
        dts = [cl.count(b)[1] * 1000 for _ in range(3)]
        rows.append({"P": P, "target": P_t, "body_bytes": len(json.dumps(b)), "count_tokens_ms": round(statistics.median(dts), 1)})
    RES["count"] = rows
    record("G7.1 count_tokens handles 100K / 128K bodies (exact size reached; latency reported)",
           all(r["P"] == r["target"] for r in rows), rows=rows)


def c_long(a, cl, text):
    rows = []
    for i, P_t in enumerate(int(x) for x in a.long_lens.split(",")):
        start = 300 * (i + 1)
        b, P = sized(cl, text, P_t, start=start, sysm=nonce() + SYS_MAIN, max_tokens=a.n)
        o = cl.stream("/v1/messages", b)
        r = dict(target=P_t, **summarize(o))
        r["finish"] = (o.get("dgxi") or {}).get("stats", {}).get("finish")
        rows.append(r)
        note(f"HTTP cold {P_t}", **r)
    RES["long"] = rows
    record(f"G7.2 HTTP cold {a.long_lens} end to end (report; 200, cold, tokens generated)",
           all(r["P"] == r["target"] and r["cached"] == 0 and r["completion"] > 0 for r in rows), rows=rows)


def c_followup(a, cl, text, overhead_rows):
    # No tools in this conversation: a reply that calls a tool shows its first byte only when the call is complete (the
    # server streams a tool_use block whole), so TTFT would measure the call's length, not the cache. The first run of
    # this check had tools, and turn 2 answered with two tool calls (engine TTFT 706 ms, first SSE content at 1076 ms).
    sysm = nonce() + SYS_MAIN
    b1, P1 = sized(cl, text, a.follow_len, start=900, sysm=sysm, max_tokens=32, tools=False, tol=16)
    o1 = cl.stream("/v1/messages", b1)
    s1 = summarize(o1)
    msgs = b1["messages"] + [{"role": "assistant", "content": o1["text"].strip() or "OK."},
                             {"role": "user", "content": text.doc(950, start=1500) +
                              "\n\nWhich function above would you test first, and with which input?"}]
    b2 = body(sysm, msgs, 64, tools=False)
    o2 = cl.stream("/v1/messages", b2)
    s2 = summarize(o2)
    s2["first_block"] = next((n for _, n in o2["events"] if n == "content_block_start"), None)
    # request overhead at this size: interpolate the in-process measurement (P ~ 101K)
    ov = None
    if overhead_rows:  # the cold-cache overhead (the server has not seen this text before turn 1), interpolated in P
        xs = sorted(overhead_rows, key=lambda r: r["P"])
        P2 = s2["P"] or 0
        lo = max([r for r in xs if r["P"] <= P2] or xs[:1], key=lambda r: r["P"])
        hi = min([r for r in xs if r["P"] >= P2] or xs[-1:], key=lambda r: r["P"])
        c = lambda r: r["cold"]["total"]  # noqa: E731
        ov = c(lo) if hi is lo else c(lo) + (c(hi) - c(lo)) * (P2 - lo["P"]) / (hi["P"] - lo["P"])
    RES["followup"] = {"turn1": s1, "turn2": s2, "overhead_ms": ov}
    K = a.follow_len // 1000
    note(f"HTTP follow-up at {K}K", turn1=s1, turn2=s2, overhead_ms=ov)
    ok_eng = s2["engine_ttft_ms"] <= 1000 and (s2["cached"] or 0) >= a.follow_len - 1000
    record(f"G7.2 cached follow-up at {K}K: engine TTFT <= 1.0 s (snapshot hit >= {K - 1}K rows)", ok_eng,
           engine_ttft_ms=s2["engine_ttft_ms"], cached=s2["cached"], P=s2["P"])
    lim = 1000 + (ov or 0) + 50  # + request overhead (measured) + 50 ms for the network and the SSE path
    record(f"G7.2 cached follow-up at {K}K: HTTP TTFT <= 1.0 s + HTTP overhead", s2["http_ttft_ms"] <= lim,
           http_ttft_ms=s2["http_ttft_ms"], limit_ms=round(lim, 1), http_minus_engine_ms=s2["http_overhead_ms"])


def gaps(events, until):
    ts = [0.0] + [t for t, _ in events if t <= until]
    return max(b - a for a, b in zip(ts, ts[1:])) if len(ts) > 1 else None


def c_pings(a, cl, text):
    b, P = sized(cl, text, 128000, start=1200, sysm=nonce() + SYS_MAIN, max_tokens=8)
    o = cl.stream("/v1/messages", b)
    first = o["events"][0] if o["events"] else None
    pre = [e for e in o["events"] if e[0] < (o["t_first"] or 1e9)]
    g = gaps(o["events"], o["t_first"] or 1e9)
    r_ant = dict(P=P, first_event=first, n_pings=sum(1 for _, n in pre if n == "ping"), max_gap_s=round(g, 2),
                 ttft_s=round(o["t_first"], 2) if o["t_first"] else None)
    record("G7.1 Anthropic stream at 128K cold: message_start at once (<= 2 s), pings <= 15 s apart until the first token",
           first is not None and first[1] == "message_start" and first[0] <= 2.0 and g <= 15.0, **r_ant)
    # OpenAI chat, 64K cold: the role chunk at once, then ": ping" comments
    sysm = nonce() + SYS_MAIN
    bb, P2 = sized(cl, text, 64000, start=1500, sysm=sysm, max_tokens=8)
    msgs = [{"role": "system", "content": sysm}, {"role": "user", "content": bb["messages"][0]["content"]}]
    o2 = cl.stream("/v1/chat/completions", {"model": "qwen", "messages": msgs, "max_tokens": 8, "temperature": 0,
                                            "stream": True, "stream_options": {"include_usage": True},
                                            "chat_template_kwargs": {"enable_thinking": False}})
    first2 = o2["events"][0] if o2["events"] else None
    g2 = gaps(o2["events"], o2["t_first"] or 1e9)
    pre2 = [e for e in o2["events"] if e[0] < (o2["t_first"] or 1e9)]
    r_oai = dict(first_event=first2, n_pings=sum(1 for _, n in pre2 if n == "comment"), max_gap_s=round(g2, 2),
                 ttft_s=round(o2["t_first"], 2) if o2["t_first"] else None)
    record("G7.1 OpenAI chat stream at 64K cold: first chunk at once (<= 2 s), keep-alive comments <= 15 s apart",
           first2 is not None and first2[0] <= 2.0 and g2 <= 15.0, **r_oai)
    RES["pings"] = {"anthropic": r_ant, "openai": r_oai}


def c_cancel(a, cl, text):
    b, P = sized(cl, text, 128000, start=1800, sysm=nonce() + SYS_MAIN, max_tokens=8)
    t0 = time.perf_counter()
    o = cl.stream("/v1/messages", b, close_after_s=10.0)
    time.sleep(0.5)
    small = body(nonce() + "You are terse.", [{"role": "user", "content": "Reply with the single word OK."}], 8, tools=False)
    o2 = cl.stream("/v1/messages", small)
    s2 = summarize(o2)
    t_done = time.perf_counter() - t0
    r = dict(P=P, closed_at_s=round(o.get("closed_at", 0), 2), next_queue_ms=s2["queue_ms"], next_http_ttft_ms=s2["http_ttft_ms"],
             next_done_after_s=round(t_done, 2), events_before_close=len(o["events"]))
    RES["cancel"] = r
    # a full 128K prefill takes about 45 s; one chunk (8192 rows) about 3 s
    record("G7.1 client disconnect during a 128K prefill cancels it: the next request waits <= 5 s", s2["queue_ms"] <= 5000, **r)


def c_overflow(a, cl, text):
    info = cl.get("/v1/models")["data"][0]
    ms = info["max_model_len"]
    b, P = sized(cl, text, ms, start=2100, sysm=nonce() + SYS_MAIN, max_tokens=16)
    st, d, _ = cl.post("/v1/messages", dict(b, stream=False))
    msg = d.get("error", {}).get("message", "") if isinstance(d, dict) else ""
    ok_a = st == 400 and d.get("type") == "error" and d["error"]["type"] == "invalid_request_error" and \
        msg == f"prompt is too long: {P} tokens > {ms - 1} maximum" and bool(CC_PATTERN.match(msg)) and \
        set(d) <= {"type", "error", "request_id"} and set(d["error"]) <= {"type", "message", "details"}
    record("G7.1 Anthropic overflow (P = max_seq): 400 invalid_request_error, Claude Code's wording and envelope", ok_a,
           P=P, max_model_len=ms, status=st, message=msg)
    for st0 in (2100, 2350, 2600, 2850, 3100):  # a re-tokenization at the cut can alternate around the target: move the cut
        try:
            bs, Ps = sized(cl, text, ms - 1, start=st0, sysm=nonce() + SYS_MAIN, max_tokens=4)
            break
        except RuntimeError as e:
            print(f"[note] sizing {ms - 1} at start={st0}: {e}", flush=True)
    else:
        raise RuntimeError(f"could not size a prompt to {ms - 1} tokens")
    st2, d2, _ = cl.post("/v1/messages", dict(bs, stream=False))
    record("G7.1 a prompt of max_seq - 1 tokens is accepted", st2 == 200 and Ps == ms - 1, P=Ps, status=st2,
           usage=d2.get("usage") if isinstance(d2, dict) else None)
    # the OpenAI request has no tools, so it gets 4K more text to stay over the limit
    msgs = [{"role": "system", "content": b["system"]},
            {"role": "user", "content": b["messages"][0]["content"] + text.doc(4000, start=2900)}]
    st3, d3, _ = cl.post("/v1/chat/completions", {"model": "qwen", "messages": msgs, "max_tokens": 16,
                                                  "chat_template_kwargs": {"enable_thinking": False}})
    e3 = d3.get("error", {}) if isinstance(d3, dict) else {}
    record("G7.1 OpenAI overflow: 400 context_length_exceeded", st3 == 400 and e3.get("code") == "context_length_exceeded"
           and e3.get("type") == "invalid_request_error", status=st3, error=e3,
           usage=d3.get("usage") if isinstance(d3, dict) else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=os.environ.get("DGXI_MODEL", "/model"), help="model dir (tokenizer, template)")
    ap.add_argument("--checks", default="overhead,count,long,followup,pings,cancel,overflow")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--long-lens", default="64000,128000", help="8.9a: cold request sizes of the `long` check")
    ap.add_argument("--follow-len", type=int, default=100000, help="8.9a: turn-1 size of the `followup` check")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    random.seed(a.seed or time.time_ns())
    from server.model_select import make_tok
    tok = make_tok(a.model)
    text = Text(tok)
    cl = Client(a.base_url.rstrip("/").removesuffix("/v1"))
    checks = a.checks.split(",")
    ov = None
    t0 = time.time()
    try:
        if "overhead" in checks:
            ov = c_overhead(a, tok, text)
        if "count" in checks:
            c_count(a, cl, text)
        if "overflow" in checks:
            c_overflow(a, cl, text)
        if "long" in checks:
            c_long(a, cl, text)
        if "followup" in checks:
            c_followup(a, cl, text, ov)
        if "pings" in checks:
            c_pings(a, cl, text)
        if "cancel" in checks:
            c_cancel(a, cl, text)
    finally:
        RES["wall_s"] = round(time.time() - t0, 1)
        RES["fails"] = FAILS
        if a.json:
            json.dump(RES, open(a.json, "w"), indent=1)
    n = len(RES["checks"])
    print(f"http_long: {n - len(FAILS)}/{n} PASS" + (f"; FAILED: {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
