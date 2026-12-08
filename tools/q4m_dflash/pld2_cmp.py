#!/usr/bin/env python3
"""Pooled comparison of sampled edit-set windows (docs/qwen4_pld2_plan.md P2.4): groups of windows A (PLD2 off) and B (PLD2 on). Sampled streams differ between the arms, so everything is pooled:
  * decode tok/s per window = sum(completion_tokens - 1) / sum(decode_ms) over every request of pld_edit_tasks.py (`reqs` of edit_results.json), split by config (thinking off / on) and task kind;
  * per class (think / prose / code / edit / bash / toolother, the shadow's classifier at the cycle start) from the shadow dumps of the same windows (req*.pld in <dir>/edit, magic PLD2):
    tokens / ms of the solo cycles (the engine's own cycle ms), plus the share of live PLD cycles and the tokens they emitted.
usage: pld2_cmp.py --off DIR[,DIR] --on DIR[,DIR] [--model /model]      (DIR = $HOME/pld-dumps/pld2/LABEL; the tokenizer is needed for the classes: run in the CPU container)"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pld2_analyze as p2  # noqa: E402
import pld_analyze as pa  # noqa: E402


def pooled(dirs):
    tot = collections.defaultdict(lambda: [0, 0.0, 0, 0])
    for d in dirs:
        for r in json.load(open(os.path.join(d, "edit_results.json"))):
            if r.get("status") != 200:
                continue
            for g in ("all", r["config"], r.get("kind", "?")):
                for q in r.get("reqs", []):
                    if not q.get("decode_ms"):
                        continue
                    t = tot[g]
                    t[0] += (q.get("completion_tokens") or 0) - 1
                    t[1] += q["decode_ms"]
                    t[2] += q.get("solo_cycles") or 0
                    t[3] += q.get("batch_cycles") or 0
    return {g: dict(tps=1000 * v[0] / v[1] if v[1] else None, tokens=v[0], ms=v[1], solo=v[2], batch=v[3]) for g, v in tot.items()}


def per_class(dirs, tk):
    acc = [[0, 0.0, 0, 0, 0] for _ in pa.CL]  # tokens, ms, cycles, live cycles, live tokens
    name_cache = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "edit", "req*.pld"))):
            rq = p2.load(f)
            if not rq["sampled"] or rq["nout"] < 8:
                continue
            cls = pa.classes(rq, tk, name_cache)
            for i, r in enumerate(rq["recs"]):
                if r[2] != 0 or r[1] <= 0 or rq["ms"][i] <= 0:
                    continue
                c = cls[int(r[0])]
                a = acc[c]
                a[0] += int(r[1])
                a[1] += float(rq["ms"][i])
                a[2] += 1
                a[3] += int(rq["live"][i])
                a[4] += int(r[1]) * int(rq["live"][i])
    return {pa.CL[c]: dict(tps=1000 * a[0] / a[1] if a[1] else None, tokens=a[0], cycles=a[2], live=a[3], live_tokens=a[4]) for c, a in enumerate(acc) if a[2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", required=True)
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    off, on = a.off.split(","), a.on.split(",")
    po, pn = pooled(off), pooled(on)
    res = dict(pooled={}, classes={})
    for g in sorted(set(po) | set(pn)):
        if g in po and g in pn and po[g]["tps"] and pn[g]["tps"]:
            res["pooled"][g] = dict(off=po[g], on=pn[g], gain=pn[g]["tps"] / po[g]["tps"] - 1.0)
            print(f"{g:16s} off {po[g]['tps']:7.2f} tok/s ({po[g]['tokens']} tok, solo {po[g]['solo']}, batch {po[g]['batch']})   on {pn[g]['tps']:7.2f} ({pn[g]['tokens']} tok, solo {pn[g]['solo']}, batch {pn[g]['batch']})   gain {100 * (pn[g]['tps'] / po[g]['tps'] - 1):+.2f} %")
    try:
        sys.path.insert(0, "/src")
        from server.tokenizer_q4m import Tok4
        tk = Tok4(a.model)
        co, cn = per_class(off, tk), per_class(on, tk)
        for c in sorted(set(co) | set(cn)):
            if c in co and c in cn:
                g = cn[c]["tps"] / co[c]["tps"] - 1.0
                res["classes"][c] = dict(off=co[c], on=cn[c], gain=g)
                print(f"class {c:10s} off {co[c]['tps']:7.2f} tok/s ({co[c]['cycles']} cyc)   on {cn[c]['tps']:7.2f} ({cn[c]['cycles']} cyc, live {cn[c]['live']}, live tokens {cn[c]['live_tokens']})   gain {100 * g:+.2f} %")
    except Exception as ex:  # noqa: BLE001
        print("class split skipped:", ex)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
