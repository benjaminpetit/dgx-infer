#!/usr/bin/env python3
"""Q4-LC bisect: teacher-forced long-context score (q4m_cuda_tfband protocol, chunked no-hook prefill) of the fast prefill with chosen layers
replaced by the Q2 reference layer (pf_configure slow_mask). Several configurations in one process (one model load).
usage: q4m_lc_bisect.py --prompts l16k=goldens/q4m/long16_cutlass,l8k=... --max-seq 16500 --chunk 8256 --cfg name=SPEC[,...] --out FILE
SPEC (append @ps for the attention-P hi + lo experiment): fast | q2 | gdn | qsa | L<i>-<j> (layer range) | list like 3+7+11 ; `gdn` = the 30 GDN layers on Q2, `qsa` = the 10 QSA layers."""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))
from q4m_cuda import CudaModel  # noqa: E402
from q4m_tfband import metrics, summarize  # noqa: E402


def mask_of(spec):
    attn = [i for i in range(40) if (i + 1) % 4 == 0]
    if spec == "fast":
        return 0
    if spec == "q2":
        return (1 << 40) - 1
    if spec == "gdn":
        return sum(1 << i for i in range(40) if i not in attn)
    if spec == "qsa":
        return sum(1 << i for i in attn)
    if spec.startswith("L"):
        a, b = spec[1:].split("-")
        return sum(1 << i for i in range(int(a), int(b) + 1))
    return sum(1 << int(i) for i in spec.split("+"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--prompts", required=True, help="name=golden dir (dir/<name>/tokens.json), comma separated")
    ap.add_argument("--max-seq", type=int, default=16500)
    ap.add_argument("--chunk", type=int, default=8256)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = CudaModel(a.model, kv_fp8=False, fast=True, chunk=a.chunk, max_seq=a.max_seq, arena_mib=6144)
    res = {}
    for ps in a.prompts.split(","):
        prompt, gd = ps.split("=")
        g = json.load(open(os.path.join(gd, prompt, "tokens.json")))
        ids = np.array(g["input_ids"] + g["output_ids"], dtype=np.int64)
        n = len(g["output_ids"])
        for spec in a.cfg.split(","):
            name, sp = spec.split("=")
            psplit = "@ps" in sp
            selo = "@sel" in sp  # on-chip select only (<= 4096 blocks = 16K tokens), the tiled long-context select is not used
            m.eng.pf_configure(slow_mask=mask_of(sp.replace("@ps", "").replace("@sel", "")), attn_psplit=psplit, sel_min_nb=4097 if selo else 513)
            m.reset()
            h, _ = m.eng.prefill(ids, 0, a.chunk, n + 1)
            blk = torch.from_numpy(h.view("int16")).view(torch.bfloat16).to(m.dev)
            lsm = torch.log_softmax(m.logits_of(blk[:n]).float(), -1).cpu().numpy()
            ms = []
            for j in range(n):
                top20 = [int(i) for i, _ in g["top20_per_step"][j]]
                lp = {i: float(lsm[j, i]) for i in top20}
                lp[g["output_ids"][j]] = float(lsm[j, g["output_ids"][j]])
                ms.append(metrics(g["top20_per_step"][j], g["output_ids"][j], int(lsm[j].argmax()), lp, -30.0))
            s_ = summarize({prompt: ms})
            s_["step0_argmax"] = int(lsm[0].argmax())
            s_["hidden_sum"] = int(h.view("int16").astype(np.int64).sum())
            s_["hidden_crc"] = int(__import__("zlib").crc32(h.tobytes()))
            s_["raw"] = ms
            res.setdefault(name, {})[prompt] = s_
            print(prompt, name, sp, json.dumps({k: v for k, v in s_.items() if k != "raw"}), flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
    for name, d in res.items():
        allm = [x for v in d.values() for x in v["raw"]]
        print("POOLED", name, json.dumps(summarize({"all": allm})), flush=True)


if __name__ == "__main__":
    main()
