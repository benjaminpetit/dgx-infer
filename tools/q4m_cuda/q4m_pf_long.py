#!/usr/bin/env python3
"""Q4 long-context comparison (16K / 64K) of the fast chunked prefill against vLLM goldens (tools/ref_dump_q4m, `last64` mode: every layer's
post_state, the final mixer output and the logits are kept for the last 64 rows). Per prompt:
  * ours (cold chunked prefill, bf16 or fp8 KV) vs the vLLM cutlass golden, per layer, rel-rms of the last 64 rows' post_state;
  * the band: the same quantity for vLLM's own auto backend run (--auto) against the cutlass run (accumulated states diverge between
    backends, so the band is measured on the same prompt, same rows);
  * final mixer output and last-row logits (rel-rms, argmax).
Declared before the runs (docs/qwen4_results.md Q4): L-A ours <= 2 x band in >= 90 % of the 40 layers (post_state) and in final.mixer_out;
L-B our next-token argmax equals the cutlass golden's.
usage: q4m_pf_long.py --model /model --cutlass goldens/q4m/long_cutlass --auto goldens/q4m/long_auto --prompts l16k,l64k --max-seq 65600 --out FILE [--kv-fp8]"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))
import _dgxi_q4m  # noqa: E402
from q4m_gates import Golden  # noqa: E402


def f32(a):
    a = np.asarray(a)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def rr(a, b):
    a, b = f32(a).ravel(), f32(b).ravel()
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--cutlass", required=True)
    ap.add_argument("--auto", default="")
    ap.add_argument("--prompts", default="l16k,l64k")
    ap.add_argument("--max-seq", type=int, default=65600)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = Golden(a.cutlass)
    A = Golden(a.auto) if a.auto else None
    eng = _dgxi_q4m.Engine(a.model, ple=True, mtp=False, max_seq=a.max_seq, kv_fp8=a.kv_fp8, arena_mib=2048)
    out = {}
    for p in a.prompts.split(","):
        ids = np.array(C.tok(p)["input_ids"], dtype=np.int64)
        eng.pf_configure(tail_rows=64)
        eng.reset()
        h, x4 = eng.prefill(ids, 0, a.chunk, 1)
        tail = eng.pf_tail()
        lg = eng.logits(h)[0]
        res = dict(T=len(ids), layers=[], kv_fp8=a.kv_fp8)
        n_in = 0
        for L in range(40):
            k = f"c0/L{L:02d}.post_state"
            gc, ec = C.get(p, k)
            ours = tail[L][-gc.shape[0]:]
            row = dict(L=L, ours=rr(ours, gc))
            if A is not None and A.has(p, k):
                ga, _ = A.get(p, k)
                row["band"] = rr(ga, gc)
                row["inside_2x"] = bool(row["ours"] <= 2.0 * row["band"])
                n_in += row["inside_2x"]
            res["layers"].append(row)
        gm, _ = C.get(p, "c0/final.mixer_out")
        gl, _ = C.get(p, "c0/logits")
        res["final_mixer"] = dict(ours=rr(h[-1], gm[-1]))
        res["logits"] = dict(ours=rr(lg, gl[-1] if gl.ndim > 1 else gl), argmax_ours=int(np.argmax(f32(lg))),
                             argmax_cutlass=int(np.argmax(f32(gl[-1] if gl.ndim > 1 else gl))))
        if A is not None:
            gma, _ = A.get(p, "c0/final.mixer_out")
            gla, _ = A.get(p, "c0/logits")
            res["final_mixer"]["band"] = rr(gma[-1], gm[-1])
            res["logits"]["band"] = rr(gla[-1] if gla.ndim > 1 else gla, gl[-1] if gl.ndim > 1 else gl)
            res["logits"]["argmax_auto"] = int(np.argmax(f32(gla[-1] if gla.ndim > 1 else gla)))
            res["layers_inside_2x_band"] = f"{n_in}/40"
            res["final_mixer"]["inside_2x"] = bool(res["final_mixer"]["ours"] <= 2.0 * res["final_mixer"]["band"])
        out[p] = res
        med = float(np.median([r["ours"] for r in res["layers"]]))
        print(p, "T", len(ids), "median per-layer rr(ours, cutlass)", round(med, 4), "inside 2x band", res.get("layers_inside_2x_band"),
              "final_mixer", res["final_mixer"], "logits", res["logits"], flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
