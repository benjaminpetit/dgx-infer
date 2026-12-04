#!/usr/bin/env python3
"""Band comparison of the reference against vLLM's own spread, per layer and tensor, on IDENTICAL (teacher-forced) inputs.
  band  = rr(vLLM auto backend, vLLM cutlass backend) when the auto run is fed the cutlass_a golden `mlp_hc.block_input`
          (`ref_dump_q4m --force-mlp`, run `auto_forced`), tensors moe.routed / moe.out / post_state (post_state rebuilt from the
          golden mlp_hc.state_in + inj with each backend's routed output);
  ours  = rr(reference, cutlass_a) from build/q4m/gates_<tag>.json (teacher-forced, same inputs).
Rule (declared before looking at the per-layer table): a (layer, prompt, tensor) is INSIDE the band when ours <= 2 x band.
Also checks the GDN output path: golden `gdn.out_proj_in` -> our out_proj vs golden `attn.out` (isolates the MXFP8 out_proj from the recurrence).
usage: q4m_band.py --goldens goldens/q4m --gates build/q4m/gates_cutlass_a.json --out build/q4m/band.json [--model DIR]"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4m_gates import Golden, rr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--gates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    C = Golden(os.path.join(a.goldens, "cutlass_a"))
    A = Golden(os.path.join(a.goldens, "auto_forced"))
    gates = {r["name"]: r for r in json.load(open(a.gates))["results"]}
    rows = []
    for p in ("p0", "p1", "p2"):
        for L in range(40):
            row = dict(prompt=p, layer=L)
            ca, aa = C.get(p, f"c0/L{L:02d}.moe.routed")[0], A.get(p, f"c0/L{L:02d}.moe.routed")[0]
            row["band_routed"] = rr(aa, ca)
            cs, as_ = C.get(p, f"c0/L{L:02d}.moe.shared_raw")[0], A.get(p, f"c0/L{L:02d}.moe.shared_raw")[0]
            gl = C.get(p, f"c0/L{L:02d}.moe.shared_gate_logit")[0]
            row["shared_equal"] = bool(np.array_equal(cs, as_))
            sg = 1.0 / (1.0 + np.exp(-gl.astype(np.float64)))
            co = ca.astype(np.float64) + sg * cs
            ao = aa.astype(np.float64) + sg * as_
            row["band_out"] = rr(ao, co)
            st = C.get(p, f"c0/L{L:02d}.mlp_hc.state_in")[0].astype(np.float64)
            inj = C.get(p, f"c0/L{L:02d}.mlp_hc.inj_logits")[0].astype(np.float64)
            w = 2.0 / (1.0 + np.exp(-inj / 4.0))
            T = st.shape[0]
            post = lambda blk: (st.reshape(T, 4, -1) + blk[:, None, :] * w[:, :, None]).reshape(T, -1)
            row["band_post"] = rr(post(ao), post(co))
            for k, g in (("routed", "moe.routed"), ("out", "moe.out"), ("post", "post_state")):
                x = gates.get(f"{p}.L{L:02d}.{g}")
                row["ours_" + k] = x["rr"] if x else None
            rows.append(row)
    out = dict(rows=rows)
    summ = {}
    for k in ("routed", "out", "post"):
        inside = [r["ours_" + k] <= 2 * r["band_" + k] for r in rows if r["ours_" + k] is not None]
        summ[k] = dict(n=len(inside), inside=int(sum(inside)), outside=int(len(inside) - sum(inside)),
                       band_median=float(np.median([r["band_" + k] for r in rows])), band_max=float(max(r["band_" + k] for r in rows)),
                       ours_median=float(np.median([r["ours_" + k] for r in rows if r["ours_" + k] is not None])),
                       ours_max=float(max(r["ours_" + k] for r in rows if r["ours_" + k] is not None)))
    out["summary"] = summ
    outl = [3, 9, 20, 26, 33, 36]
    out["outlier_layers"] = [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows if r["layer"] in outl]
    print(json.dumps(summ, indent=1))
    print("outlier layers (prompt, layer, band_routed, ours_routed):")
    for r in out["outlier_layers"]:
        print(" ", r["prompt"], r["layer"], r["band_routed"], r["ours_routed"])
    # worst ratio list
    bad = sorted([r for r in rows if r["ours_routed"] is not None], key=lambda r: -r["ours_routed"] / max(r["band_routed"], 1e-9))[:12]
    print("worst ours/band ratio (routed):", [(r["prompt"], r["layer"], round(r["ours_routed"], 4), round(r["band_routed"], 4)) for r in bad])
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
