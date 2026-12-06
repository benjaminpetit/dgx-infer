#!/usr/bin/env python3
"""Q5 speculative-decode bench for qwen4_moe (the protocol of tools/bench/spec_bench.py, Strata style): per prompt, the T = 1 fast-decode baseline and the
MTP speculative decode at fixed K and auto; generation stops at EOS (<|im_end|> 248046 / <|endoftext|> 248044), n = 256 completion tokens,
tok/s = (len(out) - 1) / decode_ms (the first token belongs to the prefill), the reported row is the MEDIAN of --reps runs.
Prompts: strata128 / strata8k (tools/bench/bench.py make_prompt, random.seed(1234), template default = thinking on), bench128 / chat1 / code2 (thinking off),
l8k (8K tokens of python source + a question, thinking off). Prompt ids come from the server's q4m tokenizer / template (server/model_select.py).
usage: q4m_spec_bench.py --model /model --prompts strata128,bench128,chat1,code2,strata8k --k 1,2,3,4,5,0 --n 256 --reps 3 --out FILE"""
import argparse
import glob
import json
import os
import random
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))

CHAT_Q = {"chat1": "Explain, in a friendly way, how photosynthesis works and why leaves change color in autumn."}
CODE_Q = {"code2": "Write a Rust function that parses a CSV line into fields, handling quoted fields and escaped quotes, with unit tests."}
STOP = [248046, 248044]


def build_prompts(model_dir, names):
    from server.model_select import make_tok, make_template
    import bench
    tok = make_tok(model_dir)
    tpl = make_template(model_dir, tok)

    def ids_of(text, think):
        kw = {} if think else {"enable_thinking": False}
        return [int(x) for x in tpl.prompt_ids([{"role": "user", "content": text}], **kw)]

    out = {}
    for n in names:
        if n in ("strata128", "strata8k"):
            random.seed(1234)
            out[n] = (ids_of(bench.make_prompt(128 if n == "strata128" else 8000), True), "chat")
        elif n == "bench128":
            rng = random.Random(1234)
            body = " ".join(rng.choices(bench.WORDS, k=128))
            out[n] = (ids_of(f"[bench1234] Summarize the following text in two sentences.\n\n{body}", False), "chat")
        elif n in CHAT_Q:
            out[n] = (ids_of(CHAT_Q[n], False), "chat")
        elif n in CODE_Q:
            out[n] = (ids_of(CODE_Q[n], False), "code")
        elif n in ("p0", "p1", "p2", "p3", "p4"):
            out[n] = ([int(x) for x in json.load(open(f"/goldens/q4m/cutlass_a/{n}/tokens.json"))["input_ids"]], "gold")
        elif n == "l8k":
            files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
            txt = ""
            for f in files:
                try:
                    txt += f"# ---- {os.path.basename(f)}\n" + open(f).read() + "\n"
                except Exception:
                    pass
                if len(tok.encode(txt)) > 8000:
                    break
            ids = tok.encode(txt)[:8000 - 120]
            body = tok.decode(ids)
            q = body + "\n\nQuestion: which function in the code above is the most complex, and how would you simplify it? Show the refactored code."
            out[n] = (ids_of(q, False), "code")
        else:
            raise SystemExit(f"unknown prompt {n}")
    return out


def begin(eng, ids, chunk=2048):
    eng.reset()
    eng.mtp_reset()
    h = None
    for c0 in range(0, len(ids), chunk):
        h, _ = eng.prefill(np.array(ids[c0:c0 + chunk], dtype=np.int64), -1, chunk, 1)
    return int(eng.argmax_logits(h[-1:])[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--prompts", default="strata128,bench128,chat1,code2,strata8k")
    ap.add_argument("--k", default="3,0")
    ap.add_argument("--tau", default="0")
    ap.add_argument("--dv", default="0", help="draft vocabulary sizes (0 = full)")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-seq", type=int, default=9728)
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--mtp-pf", default="fast", choices=["fast", "ref"], help="Q8: the drafter prefill (fast kernels, or the Q5 reference mtp_forward)")
    ap.add_argument("--out", default="")
    ap.add_argument("--dv-order", default="", help="speed hunt: draft-order file (Engine.set_draft_order)")
    ap.add_argument("--save-ids", action="store_true", help="store the generated ids of every row (corpus for q4m_draft_order.py)")
    a = ap.parse_args()
    import _dgxi_q4m as q
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    prompts = build_prompts(a.model, a.prompts.split(","))
    eng = q.Engine(a.model, max_seq=a.max_seq, kv_fp8=a.kv_fp8, arena_mib=6144)
    eng.set_mtp_prefill_fast(a.mtp_pf == "fast")
    if a.dv_order:
        print("draft order:", eng.set_draft_order(a.dv_order), "ids", flush=True)
    graph = not a.no_graph
    ks = [int(x) for x in a.k.split(",")]
    taus = [float(x) for x in a.tau.split(",")]
    dvs = [int(x) for x in a.dv.split(",")]
    res = dict(n=a.n, stop=STOP, reps=a.reps, kv_fp8=a.kv_fp8, rows=[], baseline_rows=[])
    # warm-up (graph capture of every verify T and the chain step)
    first = next(iter(prompts.values()))[0]
    for k, dv, tau in [(k, dv, tau) for k in sorted(set(ks)) for dv in dvs for tau in taus]:
        if True:
            eng.spec_generate(np.array(first, dtype=np.int64), k, tau, graph, True, 64, STOP, 1024, draft_vocab=dv)
    t0 = begin(eng, first)
    eng.fast_begin(True)
    eng.fast_generate(t0, 8, graph)
    for nm, (ids, kind) in prompts.items():
        runs = []
        comp = 0
        for r in range(a.reps):
            t0 = begin(eng, ids)
            eng.set_pdl(True)
            eng.fast_begin(True)
            ts = time.time()
            out = [int(x) for x in eng.fast_generate(t0, a.n - 1, graph)]
            dt = time.time() - ts
            seq = [t0] + out
            cut = next((i for i, t in enumerate(seq) if t in STOP), len(seq) - 1)
            comp = cut + 1
            runs.append(cut / dt * (len(out)) / max(len(out), 1))  # steps are timed over n - 1 tokens; the rate per step is what is reported
            runs[-1] = len(out) / dt
        base = statistics.median(runs)
        res["baseline_rows"].append(dict(prompt=nm, P=len(ids), tok_s=base, runs=runs, completion=comp))
        print(f"[{nm}] ({kind}) P={len(ids)} T=1 baseline {base:.1f} tok/s (median of {a.reps}) completion {comp}", flush=True)
        for tau, k, dv in [(t_, k_, d_) for t_ in taus for k_ in ks for d_ in dvs]:
            if True:
                rows = []
                for r in range(a.reps):
                    out = [int(x) for x in eng.spec_generate(np.array(ids, dtype=np.int64), k, tau, graph, True, a.n, STOP, 1024, draft_vocab=dv)]
                    st = eng.spec_stats()
                    toks = len(out) - 1
                    dec_ms = st["ms_cycles"]
                    rows.append(dict(tok_s=toks / dec_ms * 1000.0 if dec_ms else 0.0, completion=len(out), cycles=st["cycles"],
                                     tok_per_cycle=st["tok_per_cycle"], alpha1=st["alpha1"], alpha2=st["alpha2"], alpha3=st["alpha3"],
                                     ms_per_cycle=dec_ms / max(st["cycles"], 1), rows_per_cycle=st["rows"] / max(st["cycles"], 1),
                                     begin_ms=st["ms_begin"]))
                med = sorted(rows, key=lambda x: x["tok_s"])[len(rows) // 2]
                res["rows"].append(dict(prompt=nm, kind=kind, k=k, tau=tau, dv=dv, P=len(ids), **med, runs=[x["tok_s"] for x in rows]))
                if a.save_ids:
                    res["rows"][-1]["gen_ids"] = out
                print(f"[{nm}] K={'auto' if k <= 0 else k} tau={tau} dv={dv}: {med['tok_s']:.1f} tok/s  (x{med['tok_s'] / base:.2f} vs T=1)  tok/cycle {med['tok_per_cycle']:.2f}  "
                      f"alpha1 {med['alpha1']:.3f}  ms/cycle {med['ms_per_cycle']:.1f}  rows/cycle {med['rows_per_cycle']:.2f}  completion {med['completion']}", flush=True)
                if a.out:
                    json.dump(res, open(a.out, "w"), indent=1)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
