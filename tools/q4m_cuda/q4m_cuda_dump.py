#!/usr/bin/env python3
"""Dumper of the CUDA reference engine in the layout and tensor names of the vLLM goldens (tools/ref_dump_q4m, goldens/q4m/<run>):
goldens/q4m/<out>/manifest.json + <prompt>/tokens.json + <prompt>/c0|c1|c2/<name>.npy, names `L03.attn.q`, `L00.attn_hc.state_in`, `L01.ple.in`,
`final.mixer_out`, `logits` ... bf16 stored as uint16 bits. c0 = prefill of the prompt, c1 / c2 = the first two decode steps teacher-forced with the golden
run's output ids. Bulky per-token tensors keep the last 64 rows for long prompts (mode `last64`, like the goldens). With --compare GOLDEN_DIR the
tool also reports, for every name present in both, the rel-rms between the two runs (a name-match check; the numbers are accumulated-state diffs,
i.e. noise-band comparisons, not gates).
usage: q4m_cuda_dump.py --model DIR --src goldens/q4m/cutlass_a --out goldens/q4m/q2_cuda --prompts p0,p1 [--compare goldens/q4m/cutlass_a] [--kv-fp8]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))
from q4m_cuda import CudaModel, to_u16  # noqa: E402

PER_TOKEN = ("state_in", "block_input", "inj_logits", "lowrank", "xn", "attn.q", "attn.k", "attn.v", "attn.gate", "attn.o_proj_in", "attn.out",
             "gdn.", "mlp_hc", "moe.", "router_", "post_state", "embed", "ple.", "final.state", "final.mixer_out", "final.lowrank", "final.xn",
             "logits.hidden")


def gold_name(k):
    if k.startswith("ple."):
        return "L01." + k
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--src", required=True, help="golden run supplying prompts and teacher tokens")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="p0")
    ap.add_argument("--compare", default="")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--fast", action="store_true", help="Q4: run prefill / layers / moe on the fast kernels")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--keep", type=int, default=64)
    a = ap.parse_args()
    m = CudaModel(a.model, kv_fp8=a.kv_fp8, fast=a.fast, chunk=a.chunk)
    man = dict(run_id=os.path.basename(a.out.rstrip("/")), created=time.strftime("%Y-%m-%dT%H:%M:%S"), engine="csrc/engine_q4m (_dgxi_q4m) Q2 reference",
               conventions=json.load(open(os.path.join(a.src, "manifest.json")))["conventions"], prompts={})
    cmp_rows = {}
    for p in a.prompts.split(","):
        tk = json.load(open(os.path.join(a.src, p, "tokens.json")))
        pd = os.path.join(a.out, p)
        os.makedirs(pd, exist_ok=True)
        json.dump(tk, open(os.path.join(pd, "tokens.json"), "w"))
        ids = tk["input_ids"]
        out_ids = tk["output_ids"]
        T0 = len(ids)
        mode = "full" if T0 <= 400 else "last64"
        ent = {}
        m.reset()
        for ci, (tok, start) in enumerate((("prefill", 0), ("d1", T0), ("d2", T0 + 1))):
            seq = ids if ci == 0 else [out_ids[ci - 1]]
            m.taps = {}
            m.tap = True
            blk, lg = m.forward(torch.tensor(seq, dtype=torch.int64), start_pos=start)
            m.tap = False
            taps = {k: v for k, v in m.taps.items()}
            os.makedirs(os.path.join(pd, f"c{ci}"), exist_ok=True)
            T = len(seq)
            taps["logits.hidden"] = blk[-1:]
            if ci == 0:
                for L in m.gdn_layers:
                    c, s = m.eng.gdn_state(L)
                    taps[f"L{L:02d}.gdn.ssm_state_after"] = torch.from_numpy(np.ascontiguousarray(s.transpose(0, 2, 1)))  # [h, v, k] as vLLM
            for k, v in taps.items():
                gn = gold_name(k)
                arr = to_u16(v) if v.dtype == torch.bfloat16 else v.cpu().numpy()
                kept = None
                if arr.ndim >= 2 and arr.shape[0] == T and any(s in k for s in PER_TOKEN) and k != "logits":
                    first = max(0, T - a.keep) if mode == "last64" and ci == 0 else 0
                    arr = arr[first:]
                    kept = [first, T]
                fn = f"c{ci}/{gn}.npy"
                np.save(os.path.join(pd, fn), arr)
                ent[f"c{ci}/{gn}"] = dict(file=fn, shape=list(arr.shape), dtype="bfloat16" if arr.dtype == np.uint16 else str(arr.dtype),
                                          stored_as=str(arr.dtype), positions_kept=kept, description="CUDA reference engine tap (see csrc/engine_q4m)",
                                          bytes=int(arr.nbytes))
            del taps
        man["prompts"][p] = dict(mode=mode, n_input_tokens=T0, n_output_tokens=len(out_ids), tokens_file=f"{p}/tokens.json", tensors=ent)
        if a.compare:
            gm = json.load(open(os.path.join(a.compare, "manifest.json")))["prompts"][p]["tensors"]
            common = [k for k in ent if k in gm]
            miss = [k for k in gm if k not in ent]
            rows = {}
            for k in common:
                x = np.load(os.path.join(pd, ent[k]["file"]))
                y = np.load(os.path.join(a.compare, p, gm[k]["file"]))
                if x.dtype == np.uint16:
                    x = (x.astype(np.uint32) << 16).view(np.float32)
                    y = (y.astype(np.uint32) << 16).view(np.float32) if y.dtype == np.uint16 else y
                if x.shape != y.shape:
                    continue
                d = np.sqrt(np.mean(y.astype(np.float64) ** 2))
                rows[k] = float(np.sqrt(np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)) / d) if d > 0 else 0.0
            cmp_rows[p] = dict(ours=len(ent), golden=len(gm), common=len(common), golden_names_missing=len(miss), missing_sample=miss[:12],
                               median_rr=float(np.median(list(rows.values()))), n_compared=len(rows))
            print(p, json.dumps(cmp_rows[p]), flush=True)
        json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    if cmp_rows:
        json.dump(cmp_rows, open(os.path.join(a.out, "compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
