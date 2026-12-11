#!/usr/bin/env python3
"""TC2: summarise the HTTP windows of tc1_http_host.sh (steps quick3 / agent): per cell the median of the decode tok/s over the three quick runs, and for the agent turns the
median / mean decode tok/s over all turns with more than 100 generated tokens. usage: tc2_http_summary.py LABEL..."""
import glob
import json
import os
import statistics
import sys

H = os.path.expanduser("~/q4m-recipe-bench")
for lab in sys.argv[1:]:
    d = f"{H}/out_tc1_{lab}"
    cells = {}
    for f in sorted(glob.glob(d + "/quick_*.json")):
        j = json.load(open(f))
        for k, v in j["cells"].items():
            cells.setdefault(k, []).extend(r["decode_tok_s"] for r in v["runs"])
    q = {k: round(statistics.median(v), 1) for k, v in cells.items()}
    line = f"{lab}: quick(9 runs) {q}"
    af = d + "/agent.json"
    if os.path.exists(af):
        j = json.load(open(af))
        tok = []

        def walk(o):
            if isinstance(o, dict):
                if "decode_tok_s" in o and o.get("completion_tokens", o.get("completion", 0)) > 100:
                    tok.append(o["decode_tok_s"])
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(j)
        if tok:
            line += f" | agent turns n={len(tok)} median {statistics.median(tok):.1f} mean {statistics.mean(tok):.1f}"
    print(line)
