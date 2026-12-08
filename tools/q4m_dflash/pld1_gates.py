#!/usr/bin/env python3
"""PLD1 gates (docs/qwen4_pld_study.md step 1): greedy prompt-lookup drafting with DFlash. Engine module _dgxi_q4m, inside a GPU window (pld1_w.sh). One process, PLD switched
on / off with the test seam _dgxi_q4m.Engine.pld_set (takes effect at the next request); DGXI_PLD is not needed.

  exact  per prompt: greedy output of spec_generate (adaptive DFlash, PLD on) == non-speculative generate_fast, bitwise, for several PLD configurations (default L >= 12, an
         aggressive L >= 3 that fires on almost every repeated 3-gram and so verifies many wrong drafts at every width T = 2..8, keep-query variant, maxm 3, graph and eager),
         and PLD off == generate_fast. Copy-heavy prompts (a file in the prompt, 'rewrite it with X renamed') are included next to the A1 prompts. Reports whether PLD engaged.
  speed  paired, same build, same process: PLD off / on (default config) interleaved per repetition, median of --reps, per prompt; mean of per-prompt gains; tok/s =
         (completion - 1) / cycle time (prefill excluded, as S2 / A1 / A2).

usage: pld1_gates.py {exact,speed} --prompts a,b --dv-order FILE [--out FILE]"""
import argparse
import glob
import json
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_cuda"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
import a1_gates  # noqa: E402
from a1_gates import STOP, mk, sstats  # noqa: E402
from s2_gates import gen_fast, gen_spec  # noqa: E402

A1 = ["strata128", "bench128", "chat1", "code2", "strata8k", "l8k", "p0", "p1", "p2", "p3", "p4", "agent", "l14k"]
COPY = ["copy_textwrap", "copy_heapq", "copy_toolparse", "copy_pldlive", "copy_textwrap_think", "copy_sched"]
SRC = {"copy_textwrap": ("std", "textwrap.py", "wrap", False), "copy_heapq": ("std", "heapq.py", "heappush", False), "copy_sched": ("std", "sched.py", "enterabs", False),
       "copy_toolparse": ("repo", "server/toolparse_q4m.py", "parse", False), "copy_pldlive": ("repo", "csrc/engine_q4m/pld_live.hpp", "plan", False),
       "copy_textwrap_think": ("std", "textwrap.py", "fill", True)}


def copy_ids(model, name, max_tok=2600):
    from server.model_select import make_tok, make_template
    tok = make_tok(model)
    tpl = make_template(model, tok)
    kind, path, ident, think = SRC[name]
    p = os.path.join(os.path.dirname(os.__file__), path) if kind == "std" else os.path.join(ROOT, path)
    txt = open(p).read()
    ids = tok.encode(txt)
    if len(ids) > max_tok:
        txt = tok.decode(ids[:max_tok])
    body = f"Here is a file:\n\n```\n{txt}\n```\n\nRewrite this file in full, with every occurrence of `{ident}` renamed to `{ident}_v2`. Output only the code."
    kw = {} if think else {"enable_thinking": False}
    return [int(x) for x in tpl.prompt_ids([{"role": "user", "content": body}], **kw)]


def get_ids(model, names):
    out = {}
    base = [n for n in names if n not in COPY]
    if base:
        out.update({k: v[0] for k, v in a1_gates.get_prompts(model, base).items()})
    for n in names:
        if n in COPY:
            out[n] = copy_ids(model, n)
    return out


def pld_cfgs(q):
    # label, (on, minlen, maxm, skip, fp2), graph
    return [("off", (False, 12, 7, True, True), True), ("L12", (True, 12, 7, True, True), True), ("L12_keep", (True, 12, 7, False, True), True),
            ("L3", (True, 3, 7, True, False), True), ("L3_keep", (True, 3, 7, False, False), True), ("L5_m3", (True, 5, 3, True, True), True), ("L3_eager", (True, 3, 7, True, False), False)]


def do_exact(a, q, eng):
    names = a.prompts.split(",")
    ids_of = get_ids(a.model, names)
    dvs = [int(x) for x in a.dv.split(",")]
    rows, bad = [], 0
    engaged_any = 0
    try:
        for nm in names:
            ids = ids_of[nm]
            ref = gen_fast(eng, ids, a.n, STOP)
            for dv in dvs:
                for lab, cfg, graph in pld_cfgs(q):
                    if dv != dvs[0] and lab not in ("L12", "L3"):
                        continue
                    q.Engine.pld_set(*cfg)
                    out = gen_spec(q, eng, ids, a.n, 0, dv, graph)
                    st = eng.spec_stats()
                    ok = out == ref
                    bad += (not ok)
                    pc, pa, pf, pz, pl = (int(st.get(k, 0)) for k in ("pld_cyc", "pld_acc", "pld_full", "pld_zero", "pld_flush"))
                    engaged_any += pc > 0
                    rows.append(dict(prompt=nm, cfg=lab, dv=dv, graph=graph, ok=ok, n=len(out), tok_per_round=st["tok_per_cycle"], rows_per_cycle=st["rows"] / max(st["cycles"], 1),
                                     pld_cyc=pc, pld_acc=pa, pld_full=pf, pld_zero=pz, pld_flush=pl, cycles=int(st["cycles"])))
                    print(f"[{nm}] {lab} dv={dv} {'graph' if graph else 'eager'}: {'OK' if ok else 'MISMATCH'} ({len(out)} tok, {st['tok_per_cycle']:.2f} tok/round, "
                          f"{st['rows'] / max(st['cycles'], 1):.2f} rows/cyc; PLD cycles {pc}/{int(st['cycles'])} acc {pa} full {pf} zero {pz} flush {pl})", flush=True)
                    if not ok:
                        i = next((j for j in range(min(len(out), len(ref))) if out[j] != ref[j]), min(len(out), len(ref)))
                        print("   first difference at token", i, flush=True)
    finally:
        q.Engine.pld_set(False)
    print(f"==== PLD exactness: {len(rows) - bad}/{len(rows)} sequences identical to generate_fast; PLD cycles seen in {engaged_any} of the PLD-on runs", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    return bad == 0


def pm(x):
    return f"{x:+.1f} %"


def do_speed(a, q, eng):
    names = a.prompts.split(",")
    ids_of = get_ids(a.model, names)
    dv = int(a.dv.split(",")[0])
    cfg_on = (True, a.minlen, 7, a.skip == 1, True)
    # warm both modes (graphs of every key the policy and the PLD path use are captured lazily here)
    for nm in names[:2] + [n for n in names if n.startswith("copy")][:2]:
        for cfg in ((False,) + cfg_on[1:], cfg_on):
            q.Engine.pld_set(*cfg)
            gen_spec(q, eng, ids_of[nm], 96, 0, dv)
    res = []
    for nm in names:
        ids = ids_of[nm]
        runs = dict(off=[], on=[])
        for r in range(a.reps):
            for lab in ("off", "on") if r % 2 == 0 else ("on", "off"):
                q.Engine.pld_set(*((False,) + cfg_on[1:] if lab == "off" else cfg_on))
                out = gen_spec(q, eng, ids, a.n, 0, dv)
                st = eng.spec_stats()
                ss = sstats(eng)
                runs[lab].append(dict(tok_s=(len(out) - 1) / st["ms_cycles"] * 1000.0, tok_per_round=ss["tok_per_round"], rows=st["rows"] / max(st["cycles"], 1),
                                      ms_per_cycle=ss["ms_per_cycle"], n=len(out), cycles=st["cycles"], pld_cyc=st.get("pld_cyc", 0), pld_full=st.get("pld_full", 0),
                                      pld_flush=st.get("pld_flush", 0), out=out))
        same = all(x["out"] == runs["off"][0]["out"] for v in runs.values() for x in v)
        for v in runs.values():
            for x in v:
                x.pop("out")
        med = {lab: sorted(v, key=lambda x: x["tok_s"])[len(v) // 2] for lab, v in runs.items()}
        gain = 100.0 * (med["on"]["tok_s"] / med["off"]["tok_s"] - 1.0)
        pg = [100.0 * (b["tok_s"] / a_["tok_s"] - 1.0) for a_, b in zip(runs["off"], runs["on"])]
        res.append(dict(prompt=nm, off=med["off"], on=med["on"], gain=gain, pair_gains=pg, same_tokens=same, runs={k: [x["tok_s"] for x in v] for k, v in runs.items()}))
        print(f"[{nm}] off {med['off']['tok_s']:.1f} tok/s ({med['off']['tok_per_round']:.2f} tok/rd, {med['off']['ms_per_cycle']:.2f} ms/cyc)   PLD {med['on']['tok_s']:.1f} "
              f"({med['on']['tok_per_round']:.2f} tok/rd, {med['on']['rows']:.2f} rows, {med['on']['ms_per_cycle']:.2f} ms/cyc, PLD cyc {med['on']['pld_cyc']:.0f}/{med['on']['cycles']:.0f} "
              f"full {med['on']['pld_full']:.0f} flush {med['on']['pld_flush']:.0f})   gain {pm(gain)}  pairs {[round(x, 1) for x in pg]}  tokens {'identical' if same else 'DIFFER'}", flush=True)
    q.Engine.pld_set(False)
    g = [r["gain"] for r in res if not r["prompt"].startswith("copy")]
    gc = [r["gain"] for r in res if r["prompt"].startswith("copy")]
    if g:
        print(f"==== PLD vs off, A1 / strata prompts: mean of per-prompt gains {pm(statistics.mean(g))}, min {pm(min(g))}, max {pm(max(g))} ({len(g)} prompts)", flush=True)
    if gc:
        print(f"==== PLD vs off, copy-heavy prompts: mean {pm(statistics.mean(gc))}, min {pm(min(gc))}, max {pm(max(gc))} ({len(gc)} prompts)", flush=True)
    if a.out:
        json.dump(dict(rows=res, minlen=a.minlen, skip=a.skip), open(a.out, "w"), indent=1)
    return all(r["same_tokens"] for r in res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["exact", "speed"])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--prompts", default=",".join(A1 + COPY))
    ap.add_argument("--dv", default="65536")
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--minlen", type=int, default=12)
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--max-seq", type=int, default=16384)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    q, eng = mk(a)
    q.set_dflash_default(True)
    ok = do_exact(a, q, eng) if a.mode == "exact" else do_speed(a, q, eng)
    sys.exit(0 if ok in (None, True) else 1)


if __name__ == "__main__":
    main()
