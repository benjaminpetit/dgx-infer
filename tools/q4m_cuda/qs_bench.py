#!/usr/bin/env python3
"""QS bench (derived from q4m_mtpk_bench.py): paired DGXI_QSA_ONEPASS off / on in ONE process (eng.set_qsa_onepass), MTP drafter, greedy and/or sampled. Configs: off:K,on:K (K = 0 auto-K).
Original doc: MTP draft-length bench (docs/qwen4_mtp_k.md): MTP drafter only, greedy and/or sampled (T 1.0, top_p .95, top_k 20), PAIRED: for every prompt and mode the
configurations run interleaved rep by rep (config order rotates), so drift cancels in the paired comparison. Per run: tok/s, tok per cycle, ms per cycle,
rows per cycle, acc1..acc7 (P(at least i proposals accepted) per cycle). A configuration is LABEL:K[:AUTOK] with K = 0 for auto-K and AUTOK = old | new (sets
DGXI_AUTOK_CONSTS for that run: the Q5 constants and priors, or the recalibrated ones).
usage: q4m_mtpk_bench.py --model /model --prompts strata128,chat1 --mode greedy,sampled --cfg k1:1,k2:2,auto_new:0:new --reps 5 --out FILE
prompt names: those of a1_gates.get_prompts, plus lNNk = a stdlib code slice of about NN thousand tokens (l32k)"""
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
sys.path.insert(0, os.path.join(ROOT, "tools", "q4m_dflash"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
from a1_gates import get_prompts  # noqa: E402
from q4m_spec_bench import STOP  # noqa: E402


def long_prompt(model, ntok):
    """a stdlib slice of about ntok tokens (code)"""
    from server.model_select import make_tok, make_template
    tok = make_tok(model)
    tpl = make_template(model, tok)
    files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
    txt = ""
    for f in files[::-1]:
        try:
            txt += f"# ---- {os.path.basename(f)}\n" + open(f).read() + "\n"
        except Exception:
            pass
        if len(tok.encode(txt)) > ntok:
            break
    body = tok.decode(tok.encode(txt)[:ntok - 120])
    q = body + "\n\nQuestion: which function in the code above is the most complex, and how would you simplify it? Show the refactored code."
    return [int(x) for x in tpl.prompt_ids([{"role": "user", "content": q}], enable_thinking=False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--prompts", default="strata128,chat1,code2,strata8k")
    ap.add_argument("--mode", default="greedy,sampled")
    ap.add_argument("--cfg", default="k1:1,k2:2,k3:3,k4:4,auto_old:0:old,auto_new:0:new")
    ap.add_argument("--dv", type=int, default=32768)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-seq", type=int, default=40960)
    ap.add_argument("--dv-order", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    assert os.environ.get("DGXI_SPEC_DRAFTER", "mtp") == "mtp"
    import _dgxi_q4m as q
    names = a.prompts.split(",")
    lng = [n for n in names if n.startswith("l") and n.endswith("k") and n[1:-1].isdigit() and n not in ("l8k", "l14k")]
    prompts = get_prompts(a.model, [n for n in names if n not in lng])
    for n in lng:
        prompts[n] = (long_prompt(a.model, int(n[1:-1]) * 1000), "code")
    prompts = {n: prompts[n] for n in names}
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=6144)
    if a.dv_order:
        print("draft order:", eng.set_draft_order(a.dv_order), "ids", flush=True)
    cfgs = []
    for c in a.cfg.split(","):
        p = c.split(":")
        cfgs.append((p[0], int(p[1]), p[2] if len(p) > 2 else ""))
    res = dict(tag=a.tag, model=a.model, n=a.n, reps=a.reps, dv=a.dv, rows=[])

    def one(ids, k, ak, mode, seed):
        eng.set_qsa_onepass(ak == 'on')
        ak = ''
        if ak:
            os.environ["DGXI_AUTOK_CONSTS"] = ak
        else:
            os.environ.pop("DGXI_AUTOK_CONSTS", None)
        sm = (1.0, 20, 0.95, 0.0, 1.0, 0.0, 0.0, seed)
        args = (np.array(ids, dtype=np.int64), k, 0.0, True, True, a.n, list(STOP), 1024) + (sm if mode == "sampled" else ()) + (a.dv,)
        out = [int(x) for x in eng.spec_generate(*args)] if mode == "sampled" else [int(x) for x in eng.spec_generate(*args[:-1], draft_vocab=a.dv)]
        st = eng.spec_stats()
        c = max(st["cycles"], 1)
        import hashlib
        th = hashlib.sha1(np.array(out, dtype=np.int64).tobytes()).hexdigest()[:12]
        return dict(th=th, tok_s=(len(out) - 1) / st["ms_cycles"] * 1000.0, tok_per_cycle=st["tok_per_cycle"], rows=st["rows"] / c, cycles=st["cycles"], n=len(out),
                    ms_per_cycle=st["ms_cycles"] / c, acc=[st[f"acc{i}"] / c for i in range(1, 8)])

    first = next(iter(prompts.values()))[0]
    for mode in a.mode.split(","):  # warm-up: graphs for every width / K / constants
        for _, k, ak in cfgs:
            for _ in range(2):
                one(first, k, ak, mode, 1)
    for nm, (ids, kind) in prompts.items():
        for mode in a.mode.split(","):
            runs = {c[0]: [] for c in cfgs}
            for r in range(a.reps):
                rot = cfgs[r % len(cfgs):] + cfgs[:r % len(cfgs)]
                for lab, k, ak in rot:
                    runs[lab].append(one(ids, k, ak, mode, 100 + r))
            for lab, k, ak in cfgs:
                rr = runs[lab]
                same = all(runs[lab][i]["th"] == runs[cfgs[0][0]][i]["th"] for i in range(len(rr)))
                med = sorted(rr, key=lambda x: x["tok_s"])[len(rr) // 2]
                row = dict(tokens_same_as_first_cfg=same, prompt=nm, mode=mode, cfg=lab, k=k, autok=ak, P=len(ids), **med, runs=[x["tok_s"] for x in rr],
                           ms_runs=[x["ms_per_cycle"] for x in rr], rows_runs=[x["rows"] for x in rr], tpc_runs=[x["tok_per_cycle"] for x in rr],
                           acc_mean=[statistics.mean(x["acc"][i] for x in rr) for i in range(7)])
                res["rows"].append(row)
                print(f"[{a.tag}] {nm:9s} {mode:7s} {lab:9s}: {med['tok_s']:.1f} tok/s  tok/cyc {med['tok_per_cycle']:.2f}  ms/cyc {med['ms_per_cycle']:.2f}  "
                      f"same={same} rows/cyc {med['rows']:.2f}  acc1-3 {row['acc_mean'][0]:.3f} {row['acc_mean'][1]:.3f} {row['acc_mean'][2]:.3f}  runs {[round(x, 1) for x in row['runs']]}", flush=True)
            if a.out:
                json.dump(res, open(a.out, "w"), indent=1)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
