#!/usr/bin/env python3
"""Q2 item 1: does the hardware block-scaled FP4 MMA explain the MoE outliers of Q1 (docs/qwen4_results.md section 4)?
Routed experts of layers (outliers 3, 9, 20, 26, 33, 36 and normal ones) are run on the Q1 teacher-forced inputs (golden `mlp_hc.block_input`)
through (a) our mma.sync kind::mxf4nvf4 kernels (engine moe_mode 0), (b) an exact fp32 emulation of the SAME quantised operands (moe_mode 1),
(c) the Python reference (ref_forward.RefModel.moe, fp32 matmul of dequantised operands), and compared with the cutlass golden, the auto golden
(`auto_forced`, the band) and each other. rel-rms of the bf16 `moe.routed` tensors, per (prompt, layer).
usage: q4m_moe_investigate.py --model DIR --goldens goldens/q4m --out FILE [--prompts p0,p1,p2] [--layers ...]"""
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
from q4m_gates import Golden, rr  # noqa: E402
from ref_forward import RefModel  # noqa: E402

OUT = [3, 9, 20, 26, 33, 36]
NORMAL = [0, 1, 2, 5, 12, 16, 19, 30, 38, 39]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="p0,p1,p2")
    ap.add_argument("--layers", default="")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")] if a.layers else sorted(OUT + NORMAL)
    C = Golden(os.path.join(a.goldens, "cutlass_a"))
    A = Golden(os.path.join(a.goldens, "auto_forced"))
    m = CudaModel(a.model, layers=layers, mtp=False, ple=False)
    ref = RefModel(a.model, "cuda")
    rows = []
    for p in a.prompts.split(","):
        for L in layers:
            x = torch.from_numpy(C.get(p, f"c0/L{L:02d}.mlp_hc.block_input")[0]).cuda().to(BF)
            g_c = C.get(p, f"c0/L{L:02d}.moe.routed")[0]
            g_a = A.get(p, f"c0/L{L:02d}.moe.routed")[0]
            gid = C.get(p, f"c0/L{L:02d}.router_topk_ids")[0]
            res = {}
            for mode, nm in ((0, "mma"), (1, "emu")):
                m.set_moe_mode(mode)
                m.reset()
                m.tap = True
                r, s, g = m.moe(L, x)
                m.tap = False
                res[nm] = r.float().cpu().numpy()
                res[nm + "_ids"] = m.taps[f"L{L:02d}.router_topk_ids"].cpu().numpy()
                m.taps = {}
            with torch.no_grad():
                pr, ps, pg = ref.moe(L, x)
            res["py"] = pr.float().cpu().numpy()
            sets = np.mean([set(res["mma_ids"][i].tolist()) == set(gid[i].tolist()) for i in range(gid.shape[0])])
            row = dict(prompt=p, layer=L, outlier=L in OUT, router_sets_equal=float(sets),
                       mma_vs_golden=rr(res["mma"], g_c), emu_vs_golden=rr(res["emu"], g_c), py_vs_golden=rr(res["py"], g_c),
                       mma_vs_emu=rr(res["mma"], res["emu"]), mma_vs_py=rr(res["mma"], res["py"]), emu_vs_py=rr(res["emu"], res["py"]),
                       auto_vs_cutlass_band=rr(g_a, g_c))
            rows.append(row)
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            json.dump(rows, open(a.out, "w"), indent=1)
    keys = ["mma_vs_golden", "emu_vs_golden", "py_vs_golden", "mma_vs_emu", "mma_vs_py", "emu_vs_py", "auto_vs_cutlass_band"]
    for grp, name in ((True, "outlier layers"), (False, "normal layers")):
        sel = [r for r in rows if r["outlier"] == grp]
        if sel:
            print(name, {k: [round(float(np.median([r[k] for r in sel])), 5), round(float(max(r[k] for r in sel)), 5)] for k in keys}, "(median, max)")


if __name__ == "__main__":
    main()
