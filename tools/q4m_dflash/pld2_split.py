#!/usr/bin/env python3
"""Per class, split of the solo cycles of shadow dumps (PLD2 magic) into live-PLD cycles and MTP cycles: tokens/cycle, ms/cycle, tok/s, and the mean context (history length) of each group.
usage: pld2_split.py --model /model DIR [DIR...]   (DIR holds edit/req*.pld)"""
import argparse
import glob
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pld2_analyze as p2  # noqa: E402
import pld_analyze as pa  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/model")
ap.add_argument("dirs", nargs="+")
a = ap.parse_args()
sys.path.insert(0, "/src")
from server.tokenizer_q4m import Tok4  # noqa: E402
tk = Tok4(a.model)
nc = {}
acc = {}
for d in a.dirs:
    for f in sorted(glob.glob(os.path.join(d, "edit", "req*.pld"))):
        rq = p2.load(f)
        if not rq["sampled"] or rq["nout"] < 8:
            continue
        cls = pa.classes(rq, tk, nc)
        for i, r in enumerate(rq["recs"]):
            if r[2] != 0 or r[1] <= 0 or rq["ms"][i] <= 0:
                continue
            k = (pa.CL[cls[int(r[0])]], "PLD" if rq["live"][i] else "MTP")
            x = acc.setdefault(k, [0, 0, 0.0, 0.0])
            x[0] += 1
            x[1] += int(r[1])
            x[2] += float(rq["ms"][i])
            x[3] += int(r[0])
for k in sorted(acc):
    n, t, ms, ctx = acc[k]
    print("%-10s %s cycles %6d  tok/cycle %.2f  ms/cycle %.2f  tok/s %.1f  mean history %.0f" % (k[0], k[1], n, t / n, ms / n, 1000 * t / ms, ctx / n))
