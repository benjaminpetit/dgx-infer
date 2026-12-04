#!/usr/bin/env python3
"""Q4 gate: chunk invariance of the fast chunked prefill (bitwise, as Phase 5). The same prompt is prefilled with several chunk sizes
(multiples of 64); the final-mixer row and pre-mixer state of the last token, every GDN state (S and the conv history) and the hidden states
of 4 decode steps (Q2 reference decode reading the KV caches the prefill wrote) must be bit-identical for every chunk size.
usage: q4m_pf_chunk.py --model /model --prompts p4:goldens/q4m/cutlass_a,l8k:goldens/q4m/long,l16k:goldens/q4m/long --chunks 8192,4096,1024,256,64
       [--kv-fp8] --out FILE"""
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
    ap.add_argument("--prompts", default="p4:goldens/q4m/cutlass_a,l8k:goldens/q4m/long")
    ap.add_argument("--chunks", default="8192,4096,1024,256,64")
    ap.add_argument("--max-seq", type=int, default=16640)
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eng = _dgxi_q4m.Engine(a.model, ple=True, mtp=False, max_seq=a.max_seq, kv_fp8=a.kv_fp8, arena_mib=2048)
    eng.pf_configure()
    chunks = [int(c) for c in a.chunks.split(",")]
    res = []
    for spec in a.prompts.split(","):
        name, d = spec.split(":")
        ids = np.array(json.load(open(os.path.join(d, name, "tokens.json")))["input_ids"], dtype=np.int64)
        T = len(ids)
        ref = None
        for ch in chunks:
            eng.reset()
            h, x4 = eng.prefill(ids, 0, ch, 1)
            dec = []
            for j in range(4):
                hj, _ = eng.forward(ids[j:j + 1], -1)
                dec.append(hj)
            cur = dict(h=h, x4=x4, dec=np.concatenate(dec, 0))
            for L in range(40):
                if (L + 1) % 4 != 0:
                    c, s = eng.gdn_state(L)
                    cur[f"conv{L}"] = c
                    cur[f"ssm{L}"] = s
            if ref is None:
                ref = cur
                ref_ch = ch
                continue
            bad = [k for k in cur if not np.array_equal(cur[k].view(np.uint8), ref[k].view(np.uint8))]
            row = dict(prompt=name, T=T, chunk=ch, ref_chunk=ref_chunk if False else ref_ch, bitwise_equal=not bad, differing=bad[:8], n_differing=len(bad))
            print(json.dumps(row), flush=True)
            res.append(row)
    json.dump(res, open(a.out, "w"), indent=1)
    print("ALL BITWISE EQUAL" if all(r["bitwise_equal"] for r in res) else "MISMATCH")


if __name__ == "__main__":
    main()
