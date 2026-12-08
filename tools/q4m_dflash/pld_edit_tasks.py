#!/usr/bin/env python3
"""Edit-heavy synthetic agent set for the PLD shadow measurement (docs/qwen4_pld_shadow.md). Stdlib only, runs on the box host against a running server.

20 tasks. The model gets the file as a Read tool result (cat -n layout, as Claude Code's Read tool shows it) and must change it with tool calls:
  * 12 "edit" tasks (files of about 6K - 30K tokens): rename one identifier at every occurrence, one Edit call (old_string / new_string) per occurrence;
  * 8 "write" tasks (files of about 2K - 4K tokens): the same rename, delivered as a full-file Write.
Files are public code (the Python standard library of the host) and files of this repository. No private data.
4 configs per task: greedy / sampled (T 1.0, top_p 0.95, top_k 20) x thinking off / on => 80 requests.
usage: pld_edit_tasks.py --base http://127.0.0.1:8001 --repo DIR --out results.json [--budget-s 1800] [--only-config greedy_nothink,...]
Resumable: results already in --out are kept and skipped."""
import argparse
import collections
import http.client
import json
import keyword
import os
import re
import sys
import time
import urllib.parse

STD = "/usr/lib/python3.12"
EDIT_FILES = [  # (path relative to base dir, base)
    (f"{STD}/textwrap.py", "std"), (f"{STD}/heapq.py", "std"), (f"{STD}/fractions.py", "std"), (f"{STD}/statistics.py", "std"),
    (f"{STD}/configparser.py", "std"), (f"{STD}/difflib.py", "std"), (f"{STD}/argparse.py", "std"),
    ("server/convert.py", "repo"), ("server/template_q4m.py", "repo"), ("csrc/engine_q4m/session_conc.cpp", "repo"),
    ("csrc/engine_q4m/dflash_q4m.cpp", "repo"), ("csrc/engine_q4m/spec.cpp", "repo"),
]
WRITE_FILES = [
    (f"{STD}/sched.py", "std"), (f"{STD}/netrc.py", "std"), (f"{STD}/glob.py", "std"), (f"{STD}/copy.py", "std"), (f"{STD}/fnmatch.py", "std"),
    (f"{STD}/string.py", "std"), ("server/toolparse_q4m.py", "repo"), ("server/launch_q4m.py", "repo"),
]
CONFIGS = {  # name -> (sampling kwargs, thinking)
    "greedy_nothink": ({"temperature": 0}, False), "greedy_think": ({"temperature": 0}, True),
    "sampled_nothink": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, False), "sampled_think": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, True),
}
MAX_TOK = {False: 7000, True: 14000}
SYSTEM = ("You are a coding agent. You work in a repository by calling tools. Use the Edit tool for targeted changes (old_string must occur exactly once in "
          "the file, so include enough surrounding lines to make it unique) and the Write tool to write a whole file. Do not explain; make the changes.")
TOOLS = [
    {"type": "function", "function": {"name": "Read", "description": "Read a file from the filesystem.", "parameters": {"type": "object", "properties": {
        "file_path": {"type": "string", "description": "The absolute path of the file"}}, "required": ["file_path"]}}},
    {"type": "function", "function": {"name": "Edit", "description": "Replace one exact occurrence of old_string with new_string in a file. The edit fails if old_string is not unique.",
                                      "parameters": {"type": "object", "properties": {
                                          "file_path": {"type": "string"}, "old_string": {"type": "string", "description": "The exact text to replace"},
                                          "new_string": {"type": "string", "description": "The replacement text"}}, "required": ["file_path", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "Write", "description": "Write a complete file (overwrites).", "parameters": {"type": "object", "properties": {
        "file_path": {"type": "string"}, "content": {"type": "string", "description": "The full new content of the file"}}, "required": ["file_path", "content"]}}},
]
CPP_KW = set("if else for while return const static void int bool auto struct class template typename namespace using true false nullptr size_t std string vector include define "
             "double float char long unsigned switch case break continue default throw catch try new delete this public private protected virtual override sizeof".split())


def pick_ident(text, path):
    """An identifier of at least 6 characters with 3 .. 8 whole-word occurrences, preferring one that is defined in the file (def / class / a function definition)."""
    words = collections.Counter(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{5,}\b", text))
    cands = [w for w, c in words.items() if 3 <= c <= 8 and not keyword.iskeyword(w) and w not in CPP_KW and not w.startswith("__")]
    defined = [w for w in cands if re.search(r"(\bdef|\bclass)\s+" + w + r"\b", text) or re.search(r"\b[A-Za-z_:<>]+[ *&]+" + w + r"\([^;]*\)\s*(const)?\s*\{", text)]
    pool = sorted(defined or cands, key=lambda w: (-words[w], w))
    if not pool:
        raise RuntimeError(f"no identifier in {path}")
    return pool[0], words[pool[0]]


def numbered(text):
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return "\n".join(f"{i + 1:6d}\t{ln}" for i, ln in enumerate(lines))


def build_tasks(repo):
    tasks = []
    for kind, files in (("edit", EDIT_FILES), ("write", WRITE_FILES)):
        for rel, base in files:
            path = rel if base == "std" else os.path.join(repo, rel)
            text = open(path, encoding="utf-8").read()
            ident, cnt = pick_ident(text, path)
            new = ident + "_v2"
            vpath = "/work/" + os.path.basename(path) if base == "std" else "/work/" + rel
            if kind == "edit":
                task = (f"In {vpath}, rename the identifier `{ident}` to `{new}` at every occurrence (definition and uses, {cnt} occurrences as whole words). "
                        f"Read the file first, then make one Edit call per occurrence. Do not change anything else.")
            else:
                task = (f"In {vpath}, rename the identifier `{ident}` to `{new}` at every occurrence ({cnt} occurrences as whole words). Read the file first, then "
                        f"write the complete updated file back with the Write tool. Everything else must stay exactly as it is.")
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "Read", "arguments": json.dumps({"file_path": vpath})}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": numbered(text)}]
            tasks.append({"id": f"{kind}_{os.path.basename(path)}", "kind": kind, "file": vpath, "ident": ident, "occurrences": cnt, "bytes": len(text.encode()),
                          "est_tokens": int(len(text.encode()) / 3.5), "messages": msgs})
    return tasks


def post(base, body, headers=None, timeout=1800):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    h = {"content-type": "application/json"}
    h.update(headers or {})
    c.request("POST", "/v1/chat/completions", json.dumps(body), h)
    r = c.getresponse()
    d = r.read()
    c.close()
    return r.status, json.loads(d)


def run_one(base, task, cname, seed):
    """A small agent loop: the harness executes Edit / Write / Read on an in-memory copy of the file and returns tool results, until the model stops calling tools
    (at most 14 turns). Every turn is one request (the prefix cache serves the growing context)."""
    samp, think = CONFIGS[cname]
    files = {}
    msgs = list(task["messages"])
    vpath = task["file"]
    files[vpath] = "\n".join(l.split("\t", 1)[1] if "\t" in l else l for l in msgs[3]["content"].split("\n")) + "\n"
    t0 = time.time()
    tot = collections.Counter()
    names = collections.Counter()
    ok_edits = bad_edits = 0
    turns = 0
    finish = None
    plds = []
    reqs = []
    for turn in range(14):
        body = {"model": "Qwen4-35B-A3B", "messages": msgs, "tools": TOOLS, "max_tokens": MAX_TOK[think], "chat_template_kwargs": {"enable_thinking": think}}
        body.update(samp)
        if samp["temperature"] > 0:
            body["seed"] = seed * 100 + turn
        st, d = post(base, body, {"x-dgxi-debug": "1"})
        if st != 200:
            return {"task": task["id"], "config": cname, "status": st, "error": str(d)[:300], "turns": turns}
        turns += 1
        ch = d["choices"][0]
        finish = ch["finish_reason"]
        tot["prompt"] += d["usage"]["prompt_tokens"]
        tot["completion"] += d["usage"]["completion_tokens"]
        sx = (d.get("dgxi") or {}).get("stats", {}) or {}
        plds.append(sx.get("pld"))
        reqs.append({k: sx.get(k) for k in ("decode_ms", "completion_tokens", "solo_cycles", "batch_cycles", "cycles", "emitted", "ttft_ms", "pld", "drafter")})  # PLD2: per-request engine stats (pooled decode tok/s)
        m = ch["message"]
        tcs = m.get("tool_calls") or []
        if not tcs:
            break
        msgs.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": tcs})
        for tc in tcs:
            fn = tc["function"]["name"]
            names[fn] += 1
            try:
                args = json.loads(tc["function"]["arguments"])
            except ValueError:
                args = {}
            if fn == "Edit":
                fp, old, new = args.get("file_path"), args.get("old_string"), args.get("new_string")
                txt = files.get(fp)
                if txt is None or not old or txt.count(old) != 1 or new is None:
                    bad_edits += 1
                    res = "Error: old_string was not found exactly once in the file." if txt is not None else "Error: file not found."
                else:
                    files[fp] = txt.replace(old, new)
                    ok_edits += 1
                    res = f"The file {fp} has been updated."
            elif fn == "Write":
                files[args.get("file_path", vpath)] = args.get("content", "")
                res = f"File written: {args.get('file_path', vpath)}"
            elif fn == "Read":
                res = numbered(files.get(args.get("file_path"), "")) or "Error: file not found."
            else:
                res = "Error: unknown tool."
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
    return {"task": task["id"], "kind": task["kind"], "config": cname, "status": 200, "finish": finish, "turns": turns, "prompt_tokens": tot["prompt"],
            "completion_tokens": tot["completion"], "reqs": reqs, "tool_names": dict(names), "ok_edits": ok_edits, "bad_edits": bad_edits, "wall_s": round(time.time() - t0, 2),
            "rename_left": files[vpath].count(task["ident"] + "\n") if False else sum(1 for _ in re.finditer(r"\b" + re.escape(task["ident"]) + r"\b", files[vpath]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8001")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=1800)
    ap.add_argument("--only-config", default="")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    tasks = build_tasks(a.repo)
    if a.list:
        for t in tasks:
            print(t["id"], t["kind"], t["ident"], t["occurrences"], t["bytes"], t["est_tokens"])
        return
    res = json.load(open(a.out)) if os.path.exists(a.out) else []
    done = {(r["task"], r["config"]) for r in res if r.get("status") == 200}
    cfgs = [c for c in CONFIGS if not a.only_config or c in a.only_config.split(",")]
    t_end = time.time() + a.budget_s
    for ti, t in enumerate(tasks):  # task-major: a partial window still covers whole tasks over all configs
        for c in cfgs:
            if (t["id"], c) in done:
                continue
            if time.time() > t_end:
                print("budget reached", flush=True)
                json.dump(res, open(a.out, "w"), indent=1)
                return
            r = run_one(a.base, t, c, 1000 + ti)
            res.append(r)
            print(json.dumps({k: r.get(k) for k in ("task", "config", "finish", "turns", "completion_tokens", "ok_edits", "bad_edits", "wall_s", "status")}), flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
