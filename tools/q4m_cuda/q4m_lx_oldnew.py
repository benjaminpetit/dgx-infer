#!/usr/bin/env python3
"""LX regression check at 128K against the build before the LX changes (module directory on PYTHONPATH picks the build): the signature of a cold prefill of
n128k_d50 (chunk 8192: last mixer row, GDN states, 4 decode-step logits, 48 decode tokens). The prefill attention rewrite (union list uint32, word-pair offsets)
must leave the prefill bit-identical below 262144 positions; the decode / verify select now covers blocks beyond 16384, so the decode logits and tokens are
expected to differ from the old build (it ignored blocks >= 16384 in the T = 1 select).
usage (inside run_lx.sh): PYTHONPATH=/src/build/q4m_old:... python3 q4m_lx_oldnew.py --out FILE"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np  # noqa: E402

from q4m_lx_run import load, sig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--needles", default="/src/goldens/q4m/needles")
    ap.add_argument("--max-seq", type=int, default=131136)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _dgxi_q4m as q
    print("module", q.__file__, flush=True)
    eng = q.Engine(a.model, max_seq=a.max_seq, arena_mib=1024)
    ids = np.array(load(a.needles, "n128k_d50")["input_ids"], np.int64)
    eng.reset()
    eng.prefill(ids[:8192], 0, 8192, 1)
    s = sig(q, eng, ids, 8192)
    s["module"] = q.__file__
    print(json.dumps({k: v for k, v in s.items() if k != "toks"}), flush=True)
    json.dump(s, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
