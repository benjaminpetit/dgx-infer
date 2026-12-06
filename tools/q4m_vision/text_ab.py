#!/usr/bin/env python3
"""Phase V: text-only requests must be bit-identical before and after the image work. Runs a fixed set of text prompts through ServeEngine (4 slots, greedy,
cold, state digest after the prefill + digest after the last cycle) and writes tokens and digests; run once per build (BUILD=build/q4m_build_base and the new
build) and compare the two files with --compare. Also times the decode (tok/s) of each prompt.
usage: text_ab.py --out FILE            |  text_ab.py --compare A.json B.json"""
import argparse
import glob
import json
import os
import sys
import sysconfig
import time

import numpy as np

sys.path.insert(0, "/src")
STOP = [248046, 248044]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        A, B = (json.load(open(f)) for f in a.compare)
        ok = True
        for k in A["runs"]:
            x, y = A["runs"][k], B["runs"][k]
            same = x["toks"] == y["toks"] and x["digest"] == y["digest"] and x["end_digest"] == y["end_digest"]
            ok = ok and same
            print(("== " if same else "DIFF ") + k, f"n={len(x['toks'])} tok/s {x['tok_s']:.1f} -> {y['tok_s']:.1f}")
        print("TEXT A/B", "IDENTICAL" if ok else "DIFFERENT")
        sys.exit(0 if ok else 1)
    import _dgxi_q4m as q
    from server.model_select import make_tok
    tok = make_tok(a.model)
    T = lambda s: [int(x) for x in tok.encode_chat(s)]  # noqa: E731
    head = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
    tail = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    files = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "*.py")))
    long_txt = "".join(open(f, encoding="utf-8", errors="ignore").read() for f in files[:6])
    prompts = {
        "short": T(head + "Write a limerick about a GPU." + tail),
        "code": T(head + "Write a Python function that merges overlapping intervals, with tests." + tail),
        "long3k": T(head) + [int(x) for x in tok.encode(long_txt)][:3000] + T("\nSummarise the code above." + tail),
        "long9k": T(head) + [int(x) for x in tok.encode(long_txt)][3000:12000] + T("\nSummarise the code above." + tail),
    }
    se = q.ServeEngine.load(a.model, {"max_seq": 32768, "slots": 4, "slot_ctx": 16384, "arena_mib": 1024})
    se.set_cache_budget(4.0)
    runs = {}

    def wait(s):
        toks = []
        while True:
            out, st = s.poll(200)
            toks += [int(x) for x in out]
            if st == 2:
                return toks, s.stats()

    def rec(name, toks, st):
        runs[name] = dict(toks=toks, digest=[int(x) for x in st.get("digest", [])], end_digest=[int(x) for x in st.get("end_digest", [])],
                          tok_s=(len(toks) - 1) / max(st["decode_ms"], 1e-9) * 1e3, ttft_ms=st["ttft_ms"])
        print(name, len(toks), f"{runs[name]['tok_s']:.1f} tok/s ttft {st['ttft_ms']:.0f} ms", flush=True)

    for rep in range(2):
        for name, ids in prompts.items():
            toks, st = wait(se.start(np.asarray(ids, np.int32), 192, STOP, spec=True, spec_k=-1, use_cache=False, digest=True))
            rec(f"{name}/solo{rep}", toks, st)
    # restore path and 4 concurrent
    for name in ("long3k", "long9k"):
        wait(se.start(np.asarray(prompts[name], np.int32), 8, STOP, spec=True, spec_k=-1, use_cache=True))
        toks, st = wait(se.start(np.asarray(prompts[name], np.int32), 192, STOP, spec=True, spec_k=-1, use_cache=True, digest=True))
        rec(f"{name}/restore(cached={st['cached_tokens']})", toks, st)
    ss = [(n, se.start(np.asarray(ids, np.int32), 192, STOP, spec=True, spec_k=-1, use_cache=False, digest=True)) for n, ids in prompts.items()]
    for n, s in ss:
        toks, st = wait(s)
        rec(f"{n}/conc4", toks, st)
    se.shutdown()
    json.dump(dict(runs=runs), open(a.out, "w"))


if __name__ == "__main__":
    main()
