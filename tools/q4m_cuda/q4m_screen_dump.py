#!/usr/bin/env python3
"""Certified screening lm_head study (docs/qwen4_screen_head_plan.md), data collection. GPU window, the build must carry the DGXI_HEAD_DUMP hook of
Engine::fast_step (decode_fast.cpp). For a set of realistic prompts (agent / thinking prose, code, chat, long context) it prefills the prompt, then runs
T = 1 fast decode steps (greedy, or sampled on the host from the step's logits). Every step appends [f.bi (H bf16) | logits (V bf16)] to <out>/decode.bin
(the lm_head input and the kernel's own logits, bit for bit). The prompt positions' final-mixer rows (teacher forced, prefill kernels) go to
<out>/tf_hidden.npy. Index of both in <out>/index.json.
usage (GPU window): DGXI_HEAD_DUMP=build/screen/decode.bin python3 tools/q4m_cuda/q4m_screen_dump.py --model /model --out build/screen"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
STOP = {248046, 248044}

AGENT_SYS = (
    "You are an autonomous coding agent working in a git repository. You can call tools: read_file(path), list_dir(path), grep(pattern, path), "
    "run(cmd) and edit(path, old, new). Think step by step about what to inspect before acting, explain your reasoning briefly, then emit tool calls "
    "as JSON objects on their own lines. Never invent file contents: read them first. Keep changes minimal and run the tests after every edit."
)
AGENT_USER = (
    "The CI job `unit` fails on main since yesterday with:\n\n"
    "```\nFAILED tests/test_parser.py::test_quoted_fields - AssertionError: assert ['a', 'b,c', 'd'] == ['a', '\"b', 'c\"', 'd']\n```\n\n"
    "The parser lives in src/csvlite/parser.py:\n\n```python\n"
    "def split_line(line, sep=','):\n    out, cur, q = [], [], False\n    for ch in line:\n        if ch == '\"':\n            q = not q\n"
    "        elif ch == sep and not q:\n            out.append(''.join(cur)); cur = []\n        else:\n            cur.append(ch)\n"
    "    out.append(''.join(cur))\n    return out\n```\n\nFind the cause (the test or the code), fix it, and tell me what you changed."
)
THINK = [
    "A CUDA GEMV kernel reaches only 70 % of the memory bandwidth floor on a unified-memory GPU. List the likely causes and design an investigation plan, in order.",
    "We want to split a monolithic Django application into services. Think about data ownership, deployment, migrations and the main risks, then propose a plan.",
    "My Python asyncio server sometimes hangs after a few hours under load. What could cause it and how would you find out?",
    "A bag has 4 red and 6 blue balls. I draw 3 without replacement. What is the probability that at least two are red? Show the reasoning.",
]
CODE = [
    "Write a Rust function that parses a CSV line into fields, handling quoted fields and escaped quotes, with unit tests.",
    "Implement an LRU cache in C++17 with O(1) get and put, using std::list and std::unordered_map. Include a short main() test.",
    "Write a TypeScript debounce function with cancel() and flush(), fully typed, and Jest tests for it.",
    "Write a Python script that walks a directory tree, finds duplicate files by SHA-256, and prints groups sorted by size.",
]
CHAT = [
    "Explain, in a friendly way, how photosynthesis works and why leaves change color in autumn.",
    "Give me a three day itinerary for a first visit to Lisbon.",
    "Write a polite email to my landlord asking to fix a leaking kitchen tap.",
    "What are the arguments for and against a four day working week?",
]


def host_sample(lg_u16, rng, temp, top_k, top_p):
    x = (lg_u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64) / temp
    if top_k > 0:
        kth = np.partition(x, -top_k)[-top_k]
        x = np.where(x >= kth, x, -np.inf)
    p = np.exp(x - x.max())
    p /= p.sum()
    if top_p < 1.0:
        o = np.argsort(-p, kind="stable")
        c = np.cumsum(p[o])
        keep = o[: int(np.searchsorted(c, top_p) + 1)]
        q = np.zeros_like(p)
        q[keep] = p[keep]
        p = q / q.sum()
    return int(rng.choice(len(p), p=p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--n-long", type=int, default=256)
    ap.add_argument("--long-tokens", type=int, default=30000)
    ap.add_argument("--tf-per-prompt", type=int, default=400, help="teacher-forced prompt rows kept per prompt (the last ones)")
    a = ap.parse_args()
    dump = os.environ.get("DGXI_HEAD_DUMP", "")
    if not dump:
        raise SystemExit("set DGXI_HEAD_DUMP")
    if os.path.exists(dump):
        os.remove(dump)
    os.makedirs(a.out, exist_ok=True)
    import _dgxi_q4m as q
    from server.model_select import make_tok, make_template
    tok = make_tok(a.model)
    tpl = make_template(a.model, tok)

    def ids_of(msgs, think):
        kw = {} if think else {"enable_thinking": False}
        return [int(x) for x in tpl.prompt_ids(msgs, **kw)]

    files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
    txt = ""
    for f in files:
        try:
            txt += f"# ---- {os.path.basename(f)}\n" + open(f).read() + "\n"
        except Exception:
            pass
        if len(txt) > a.long_tokens * 5:
            break
    body = tok.decode(tok.encode(txt)[: a.long_tokens])
    # (name, category, messages, thinking, mode); mode: greedy | s1 (T 1.0 top_k 20 top_p 0.95) | s07 (T 0.7 top_p 0.9)
    plan = [("agent", "agent", [{"role": "system", "content": AGENT_SYS}, {"role": "user", "content": AGENT_USER}], True, "greedy"),
            ("agent_s", "agent", [{"role": "system", "content": AGENT_SYS}, {"role": "user", "content": AGENT_USER}], True, "s1")]
    for i, t in enumerate(THINK):
        plan.append((f"think{i}", "think", [{"role": "user", "content": t}], True, ["greedy", "s1", "s07", "s1"][i]))
    for i, t in enumerate(CODE):
        plan.append((f"code{i}", "code", [{"role": "user", "content": t}], False, ["greedy", "s07", "s1", "greedy"][i]))
    for i, t in enumerate(CHAT):
        plan.append((f"chat{i}", "chat", [{"role": "user", "content": t}], False, ["s1", "greedy", "s07", "s1"][i]))
    plan.append(("long", "long", [{"role": "user", "content": body + "\n\nQuestion: which function in the code above is the most complex, and how "
                                     "would you simplify it? Show the refactored code."}], False, "greedy"))
    plan.append(("long_s", "long", [{"role": "user", "content": body + "\n\nSummarize what each module above is for, one line per module."}], False, "s1"))
    max_seq = max(len(ids_of(m, th)) for _, _, m, th, _ in plan) + max(a.n, a.n_long) + 64
    max_seq = (max_seq + 1023) // 1024 * 1024
    print("max_seq", max_seq, flush=True)
    eng = q.Engine(a.model, max_seq=max_seq, arena_mib=6144)
    rng = np.random.default_rng(1234)
    index = dict(H=2048, V=248320, decode=[], tf=[])
    tf_rows = []
    nrec = 0
    t0 = time.time()
    for name, cat, msgs, think, mode in plan:
        ids = ids_of(msgs, think)
        n_gen = a.n_long if cat == "long" else a.n
        eng.reset()
        CH = 2048
        pre = ids[:-1]
        hs = []
        for c0 in range(0, len(pre), CH):
            part = pre[c0:c0 + CH]
            h, _ = eng.prefill(np.array(part, dtype=np.int64), -1, CH, len(part))
            hs.append(np.asarray(h))
        hp = np.concatenate(hs, 0)
        keep = hp[-a.tf_per_prompt:]
        for j in range(keep.shape[0]):
            index["tf"].append(dict(prompt=name, cat=cat, pos=len(pre) - keep.shape[0] + j))
        tf_rows.append(keep)
        eng.set_pdl(False)
        eng.fast_begin(False)
        cur = ids[-1]
        gen = []
        for s in range(n_gen):
            nx, lg = eng.fast_step(int(cur), True, True)
            index["decode"].append(dict(prompt=name, cat=cat, mode=mode, step=s, ctx=len(ids) + s))
            nrec += 1
            if mode == "greedy":
                nt = int(nx)
            elif mode == "s1":
                nt = host_sample(np.asarray(lg), rng, 1.0, 20, 0.95)
            else:
                nt = host_sample(np.asarray(lg), rng, 0.7, 0, 0.9)
            gen.append(nt)
            cur = nt
            if nt in STOP:
                break
        print(f"{name:8s} {cat:6s} {mode:6s} prompt {len(ids):6d} gen {len(gen):4d}  records {nrec}  {time.time() - t0:.0f} s  "
              f"text: {tok.decode(gen[:40])!r}", flush=True)
        json.dump(index, open(os.path.join(a.out, "index.json"), "w"))
    np.save(os.path.join(a.out, "tf_hidden.npy"), np.concatenate(tf_rows, 0).astype(np.uint16))
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"))
    sz = os.path.getsize(dump)
    assert sz == nrec * (2048 + 248320) * 2, (sz, nrec)
    print(f"done: {nrec} decode records, {sum(r.shape[0] for r in tf_rows)} teacher-forced rows, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
