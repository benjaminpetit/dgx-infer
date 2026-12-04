#!/usr/bin/env python3
"""Q2 item 1 follow-up: where do the Python reference (ref_forward.nvfp4_act_quant, exact division) and the CUDA quantiser
(csrc/engine_q4m/quant.cuh nvfp4_quant_group_codes: vLLM's rcp.approx.ftz sequence) differ, and is the CUDA path bit-equal to the
vLLM `auto` backend? Inputs: golden `mlp_hc.block_input` of the layers; per expert gate/up input scale 1/input_scale.
usage: q4m_quant_probe.py --model DIR --goldens goldens/q4m --out FILE"""
import argparse, json, os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "q4m_ref"))
from q4m_cuda import CudaModel, BF, to_u16  # noqa: E402
from q4m_gates import Golden, rr  # noqa: E402
from ref_forward import nvfp4_act_quant, RefModel  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--goldens", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0,3,9,20,26,33,36,39")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    C = Golden(os.path.join(a.goldens, "cutlass_a")); A = Golden(os.path.join(a.goldens, "auto_forced"))
    m = CudaModel(a.model, layers=layers, mtp=False, ple=False, experts=True)
    ref = RefModel(a.model, "cuda")
    rows = []
    lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    for L in layers:
        p = "p2"
        x = C.get(p, f"c0/L{L:02d}.mlp_hc.block_input")[0]
        xt = torch.from_numpy(x).cuda().to(BF)
        ins = float(ref._t(f"model.language_model.layers.{L}.mlp.experts.0.gate_proj.input_scale"))
        gs = float(np.float32(1.0 / ins))
        codes, sc = m.eng.quant_probe(to_u16(xt), 2048, gs)
        # python reference quantiser
        a_q, s_q = nvfp4_act_quant(xt, torch.tensor(1.0 / ins, dtype=torch.float32, device="cuda"))
        s_py = s_q.cpu().numpy()  # e4m3-rounded scale values
        s_cu = torch.from_numpy(sc.astype(np.uint8)).view(torch.float8_e4m3fn).float().numpy()
        nib = np.stack([codes & 15, codes >> 4], -1).reshape(codes.shape[0], -1)
        v_cu = lut[nib & 7] * np.where(nib & 8, -1.0, 1.0).astype(np.float32)
        v_py = a_q.cpu().numpy()
        row = dict(layer=L, scale_bytes_differ=float(np.mean(s_py != s_cu)), codes_differ=float(np.mean(v_py != v_cu)),
                   groups=int(s_py.size))
        # engine routed vs auto golden (bit equality of the backend result)
        m.set_moe_mode(0); m.reset()
        r, _, _ = m.moe(L, xt)
        ga = A.get(p, f"c0/L{L:02d}.moe.routed")[0]; gc = C.get(p, f"c0/L{L:02d}.moe.routed")[0]
        rn = r.float().cpu().numpy()
        row.update(ours_vs_auto_rr=rr(rn, ga), ours_vs_auto_bit_equal=float(np.mean(rn.view(np.uint32) == ga.view(np.uint32))),
                   ours_vs_cutlass_rr=rr(rn, gc))
        rows.append(row); print(json.dumps(row), flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
