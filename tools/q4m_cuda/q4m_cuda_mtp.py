#!/usr/bin/env python3
"""Q2 MTP gate for the CUDA engine (same two parts as tools/q4m_ref/q4m_mtp.py):
 (a) drafter forward on vLLM's own `hidden_in` + ids (goldens/q4m/mtp_auto, all rows of the drafter prefill pass): sample_hidden rr, logits rr,
     draft argmax agreement with vLLM's drafter (plan gate >= 98 %);
 (b) alpha_1 of our own stack on the cutlass_a continuation: main model over input+output, drafter on our own pre-mixer states, draft token vs the
     next-next greedy token (cutlass path and our own main).
usage: q4m_cuda_mtp.py --model DIR --mtp goldens/q4m/mtp_auto --main goldens/q4m/cutlass_a --out FILE"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))
from q4m_cuda import CudaModel, BF  # noqa: E402
from q4m_gates import rr, cosine  # noqa: E402
from q4m_mtp import ld  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="p0,p1,p2,p3,p4")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--fast", action="store_true", help="Q4: run prefill / layers / moe on the fast kernels")
    ap.add_argument("--chunk", type=int, default=8192)
    a = ap.parse_args()
    m = CudaModel(a.model, kv_fp8=a.kv_fp8, fast=a.fast, chunk=a.chunk)
    res = {}
    for p in a.prompts.split(","):
        d = os.path.join(a.mtp, p)
        if not os.path.exists(os.path.join(d, "mtp.input_ids.npy")):
            print(p, "no mtp golden", flush=True)
            continue
        ids = torch.from_numpy(ld(os.path.join(d, "mtp.input_ids.npy")).astype(np.int64))
        pos = torch.from_numpy(ld(os.path.join(d, "mtp.positions.npy")).astype(np.int64)).reshape(-1)[:len(ids)]
        hin = torch.from_numpy(ld(os.path.join(d, "mtp.hidden_in.npy"), True)).to(BF)
        gs = ld(os.path.join(d, "mtp.sample_hidden.npy"), True)
        gm = ld(os.path.join(d, "mtp.multi_hidden.npy"), True)
        m.reset()
        sh, mh = m.mtp_forward(ids, hin.cuda(), pos)
        r = dict(rows=int(len(ids)), sample_hidden_rr=rr(sh.float().cpu().numpy(), gs), multi_hidden_rr=rr(mh.float().cpu().numpy(), gm),
                 sample_hidden_cos=cosine(sh.float().cpu().numpy(), gs))
        gl_path = os.path.join(d, "mtp.logits.npy")
        if os.path.exists(gl_path):
            gl = np.load(gl_path, mmap_mode="r")
            n = min(gl.shape[0], sh.shape[0])
            agree = 0
            rrs = []
            for s0 in range(0, n, 256):
                g = torch.from_numpy(np.array(gl[s0:min(n, s0 + 256)])).cuda()
                o = m.logits_of(sh[s0:s0 + g.shape[0]]).float()
                agree += int((g.argmax(-1) == o.argmax(-1)).sum())
                rrs.append(float(((o - g).pow(2).mean() / g.pow(2).mean()).sqrt()))
            r.update(draft_argmax_agreement=agree / n, logits_rr_mean=float(np.mean(rrs)), logits_rows=n)
        tk = json.load(open(os.path.join(d, "mtp.tokens.json")))
        r["vllm_spec_metrics"] = tk.get("spec_metrics")
        t = json.load(open(os.path.join(a.main, p, "tokens.json")))
        seq = torch.tensor(t["input_ids"] + t["output_ids"], dtype=torch.int64)
        L0 = len(t["input_ids"])
        T = len(seq)
        m.reset()
        blk, lg = m.forward(seq)
        X4 = m.last_state
        m.eng.mtp_reset()
        sh2, _ = m.mtp_forward(seq[1:], X4[:-1], torch.arange(0, T - 1))
        draft = m.argmax_of(sh2)
        main = m.argmax_of(blk)
        rows = list(range(L0 - 1, T - 2))
        r.update(alpha1_ours_vs_cutlass_path=float(np.mean([int(draft[t_]) == int(seq[t_ + 2]) for t_ in rows])),
                 alpha1_ours_vs_own_main=float(np.mean([int(draft[t_]) == int(main[t_ + 1]) for t_ in rows])), alpha_rows=len(rows))
        res[p] = r
        print(p, json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
