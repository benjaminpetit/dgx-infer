#!/usr/bin/env python3
"""MTP reference vs vLLM (goldens/q4m/mtp_cutlass, produced by `ref_dump_q4m --mtp`: drafter call 0 = the drafter pass over the whole
prompt with vLLM's own main-model hidden states).
 (a) drafter forward from the golden `hidden_in` + `input_ids`: sample_hidden / multi_hidden rr, logits rr, draft argmax agreement
     with vLLM's drafter (plan gate >= 98 %);
 (b) alpha_1 of our own stack on the cutlass_a continuation (main model teacher-forced over input+output, drafter on the pre-mixer
     states): fraction of rows where the draft token equals the next-next greedy token, next to vLLM's measured acceptance
     (spec_metrics of the --mtp run, num_speculative_tokens 1).
usage: q4m_mtp.py --model DIR --mtp goldens/q4m/mtp_cutlass --main goldens/q4m/cutlass_a --out build/q4m/mtp_gates.json"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_forward import RefModel, BF  # noqa: E402
from q4m_gates import rr, cosine  # noqa: E402


def ld(path, bf=False):
    a = np.load(path)
    if bf:
        a = (a.astype(np.uint32) << 16).view(np.float32)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="p0,p1,p2,p3,p4")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    m = RefModel(a.model, a.device)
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
        with torch.no_grad():
            sh, mh = m.mtp_forward(ids, hin.to(m.dev), pos.to(m.dev))
        r = dict(rows=int(len(ids)), sample_hidden_rr=rr(sh.float().cpu().numpy(), gs), multi_hidden_rr=rr(mh.float().cpu().numpy(), gm),
                 sample_hidden_cos=cosine(sh.float().cpu().numpy(), gs))
        lg_ours = m.logits_of(sh).float()
        gl_path = os.path.join(d, "mtp.logits.npy")
        if os.path.exists(gl_path):
            gl = np.load(gl_path, mmap_mode="r")
            n = min(gl.shape[0], lg_ours.shape[0])
            agree = 0
            rrs = []
            for s0 in range(0, n, 256):
                g = torch.from_numpy(np.array(gl[s0:min(n, s0 + 256)])).to(m.dev)
                o = lg_ours[s0:s0 + g.shape[0]]
                agree += int((g.argmax(-1) == o.argmax(-1)).sum())
                rrs.append(float(((o - g).pow(2).mean() / g.pow(2).mean()).sqrt()))
            r.update(draft_argmax_agreement=agree / n, logits_rr_mean=float(np.mean(rrs)), logits_rows=n)
        tk = json.load(open(os.path.join(d, "mtp.tokens.json")))
        r["vllm_spec_metrics"] = tk.get("spec_metrics")
        # (b) alpha_1 of our stack on the cutlass_a continuation
        t = json.load(open(os.path.join(a.main, p, "tokens.json")))
        seq = torch.tensor(t["input_ids"] + t["output_ids"], dtype=torch.int64)
        L0 = len(t["input_ids"])
        m.reset()
        with torch.no_grad():
            blk, lg = m.forward(seq)
            X4 = m.last_state  # [T,4H] pre-final-mixer state of every row
            m.kv.pop("mtp", None)
            T = len(seq)
            sh, _ = m.mtp_forward(seq[1:].to(m.dev), X4[:-1], torch.arange(0, T - 1, device=m.dev))
            draft = m.logits_of(sh).argmax(-1).cpu()  # row t predicts token t+2
            main = m.logits_of(blk).argmax(-1).cpu()   # row t predicts token t+1 (our greedy)
        # acceptance on continuation rows: row t (t >= L0-1): draft[t] == seq[t+2] (the target token) where seq is the cutlass greedy path
        rows = [t_ for t_ in range(L0 - 1, T - 2)]
        ours_alpha_vs_path = float(np.mean([int(draft[t_]) == int(seq[t_ + 2]) for t_ in rows]))
        ours_alpha_vs_ourmain = float(np.mean([int(draft[t_]) == int(main[t_ + 1]) for t_ in rows]))
        r.update(alpha1_ours_vs_cutlass_path=ours_alpha_vs_path, alpha1_ours_vs_own_main=ours_alpha_vs_ourmain, alpha_rows=len(rows))
        res[p] = r
        print(p, json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
