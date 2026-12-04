#!/usr/bin/env python3
"""Dump the Q5 bench / alpha prompts as token ids (JSON) so that the vLLM client (stdlib only) and the engine use the same ids.
usage: q4m_make_prompts.py --model DIR --golden DIR --out FILE"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from q4m_spec_bench import build_prompts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--golden", default="/goldens/q4m/cutlass_a")
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="strata128,bench128,chat1,code2,strata8k,l8k")
    a = ap.parse_args()
    out = {k: v[0] for k, v in build_prompts(a.model, a.names.split(",")).items()}
    for p in ("p0", "p1", "p2", "p3", "p4"):
        f = os.path.join(a.golden, p, "tokens.json")
        if os.path.exists(f):
            out[p] = json.load(open(f))["input_ids"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
