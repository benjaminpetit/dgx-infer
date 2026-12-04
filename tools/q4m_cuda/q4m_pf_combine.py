#!/usr/bin/env python3
"""Q4: the staged COMBINE epilogue (vectorised, default) must equal the scalar one bit for bit. layer_fast on a golden prompt for some layers
with both settings; every output bit must agree. usage: q4m_pf_combine.py --model /model --golden goldens/q4m/cutlass_a --prompt p2 --layers 0,3,7 --out FILE"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _dgxi_q4m  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--golden", default="goldens/q4m/cutlass_a")
    ap.add_argument("--prompt", default="p2")
    ap.add_argument("--layers", default="0,1,2,3,7,11,19,39")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = np.array(json.load(open(os.path.join(a.golden, a.prompt, "tokens.json")))["input_ids"], dtype=np.int64)
    eng = _dgxi_q4m.Engine(a.model, ple=True, mtp=False, max_seq=8192, arena_mib=2048)
    eng.pf_configure()
    eng.reset()
    eng.set_tap(True)
    eng.forward(ids, -1)
    taps = eng.take_taps()
    eng.set_tap(False)
    res = []
    for L in [int(x) for x in a.layers.split(",")]:
        X = taps["ple.in" if L == 1 else f"L{L:02d}.attn_hc.state_in"]
        outs = []
        for staged in (True, False):
            eng.pf_set_combine_staged(staged)
            eng.reset()
            outs.append(eng.layer_fast(L, X, ids, 0))
        eq = bool(np.array_equal(outs[0], outs[1]))
        res.append(dict(L=L, bit_identical=eq))
        print(res[-1], flush=True)
    eng.pf_set_combine_staged(True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("ALL IDENTICAL" if all(r["bit_identical"] for r in res) else "MISMATCH")


if __name__ == "__main__":
    main()
