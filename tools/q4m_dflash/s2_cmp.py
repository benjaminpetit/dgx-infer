#!/usr/bin/env python3
"""S2 report (not a gate): the CUDA drafter against the CPU reference (tools/q4m_dflash/ref_dflash2.py, fp32) fed the SAME tap rows.

The engine's dump (s2_gates.py dump, DFlash cycles with the full lm_head) holds, per prompt, the prefill entry (the last <= 2048 prompt tap rows, the first draft) and
one entry per cycle (the tap rows of the verify rows, the committed count c, the pending token, the drafts and top-16 candidates the CUDA drafter produced after
that cycle).  Here the reference rebuilds the drafter context from those rows (committed rows only, cumulative) and drafts the same block; compared per position:
top-16 candidate overlap, greedy draft agreement (the S1-a protocol, S1.3 of docs/qwen4_results.md: 97.4 % agreement / 0.974 overlap at k = 3 against vLLM).

usage: s2_cmp.py --dump-dir D --model /model --ckpt /ckpt [--prompts a,b] [--rounds 30] [--out FILE]   (CPU; torch + safetensors)"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ref_dflash2 as R  # noqa: E402


def load_head(model_dir):
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        with safe_open(os.path.join(model_dir, idx[name]), "pt", device="cpu") as f:
            out[name] = f.get_tensor(name).float()
    return out["model.language_model.embed_tokens.weight"], out["lm_head.weight"]


def bf16_bits_to_f32(a):
    return torch.from_numpy(np.ascontiguousarray(a).astype(np.uint32) << 16).view(torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--model", default="/model")
    ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) - 2))
    cfg, w = R.load(a.ckpt, torch.float32)
    emb, head = load_head(a.model)
    print("loaded reference + head", flush=True)
    files = sorted(glob.glob(os.path.join(a.dump_dir, "*.npz")))
    if a.prompts:
        files = [f for f in files if os.path.basename(f)[:-4] in a.prompts.split(",")]
    tot = dict(steps=0, agree=0, overlap=0.0, blocks=0, blocks_equal=0, pos_steps=None)
    per = {}
    for fn in files:
        nm = os.path.basename(fn)[:-4]
        z = np.load(fn)
        n = int(z["n_rounds"][0])
        kv = R.DraftKV(cfg)
        agree = np.zeros(8)
        cnt = np.zeros(8)
        ovl = np.zeros(8)
        blocks = eq = 0
        t0 = time.time()
        for i in range(min(n, a.rounds + 1)):
            T, c, pos0, k = int(z[f"r{i}_T"]), int(z[f"r{i}_c"]), int(z[f"r{i}_pos0"]), int(z[f"r{i}_k"])
            taps = bf16_bits_to_f32(z[f"r{i}_taps"])
            rows = c if T else taps.shape[0]  # prefill entry: all rows are context
            positions = torch.arange(pos0, pos0 + rows)
            R.context_step(cfg, w, kv, taps[:rows], positions)
            if i + 1 >= n:
                break
            anchor = int(z[f"r{i + 1}_anchor"])  # the pending token after this entry = the anchor of this entry's block
            last_pos = pos0 + rows - 1
            d = R.draft_block(cfg, w, kv, lambda ids: emb[ids], head, last_pos, anchor, k)
            ours = z[f"r{i}_draft"].astype(np.int64)
            ours_c = z[f"r{i}_cand_tok"].astype(np.int64)
            ref_t = d["tokens"].numpy()
            ref_c = d["cand"].numpy()
            same = 0
            for s in range(k):
                cnt[s] += 1
                agree[s] += int(ref_t[s] == ours[s])
                same += int(ref_t[s] == ours[s])
                ovl[s] += len(set(ref_c[s].tolist()) & set(ours_c[s].tolist())) / 16.0
            blocks += 1
            eq += int(same == k)
        per[nm] = dict(entries=min(n, a.rounds + 1), blocks=blocks, agree=[float(agree[s] / max(cnt[s], 1)) for s in range(3)],
                       overlap=[float(ovl[s] / max(cnt[s], 1)) for s in range(3)], blocks_equal=eq, secs=time.time() - t0)
        print(f"[{nm}] blocks {blocks}: draft agreement/position {per[nm]['agree']}, top-16 overlap/position {per[nm]['overlap']}, whole blocks equal {eq}/{blocks}  ({time.time() - t0:.0f}s)", flush=True)
        tot["steps"] += int(cnt.sum())
        tot["agree"] += int(agree.sum())
        tot["overlap"] += float(ovl.sum())
        tot["blocks"] += blocks
        tot["blocks_equal"] += eq
    if tot["steps"]:
        res = dict(pooled=dict(steps=tot["steps"], draft_agreement=tot["agree"] / tot["steps"], top16_overlap=tot["overlap"] / tot["steps"], blocks=tot["blocks"],
                               blocks_equal=tot["blocks_equal"] / max(tot["blocks"], 1)), per_prompt=per)
        print("POOLED", json.dumps(res["pooled"]), flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
