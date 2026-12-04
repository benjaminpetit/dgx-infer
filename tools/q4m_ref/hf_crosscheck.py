#!/usr/bin/env python3
"""Q1 HF-moe module cross-check (docs/qwen4_plan.md section 4.1): HF decoder sub-modules instantiated with the LIL config and
fed weights dequantised from the LIL checkpoint, compared with the q4m reference ops of ref_forward.py in unquantised mode
(mx_act=False, a4=False: bf16 activations, dequantised weights) on golden inputs. CPU only.

The image's transformers (5.24.1) has no qwen4_moe; transformers.models.qwen4_moe (third_party/ref_qwen4, commit c7dbc44b) needs a newer
masking_utils. HF `Qwen4MoeText*` are pure subclasses of the `Qwen4ExpText*` classes (modular_qwen4_moe.py), so the image's
`Qwen4ExpText*` classes are instantiated with the qwen4_moe config: same code path, other dimensions. usage: hf_crosscheck.py --model DIR --goldens goldens/q4m/cutlass_a --out build/q4m/hf_crosscheck.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_forward import RefModel, BF, mxfp8_dequant_w, e2m1_decode, gemma_rms_grouped  # noqa: E402
from q4m_gates import Golden, rr  # noqa: E402

from transformers.models.qwen4_exp import modeling_qwen4_exp as M  # noqa: E402
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig  # noqa: E402

P = "model.language_model."
res = []


def rec(name, ours, theirs, gate):
    ours, theirs = ours.float().numpy(), theirs.float().numpy()
    r = rr(ours, theirs)
    res.append(dict(name=name, rr=r, gate=gate, ok=bool(r <= gate)))
    print(f"{name}: rr={r:.3e} gate={gate:g} {'ok' if r <= gate else 'FAIL'}", flush=True)


def dq_linear(m, base):
    if m.ck.has(base + ".weight_scale") and m.ck.hdr[base + ".weight_scale"][0] == "U8":
        return mxfp8_dequant_w(m.ck.get(base + ".weight"), m.ck.get(base + ".weight_scale"))
    return m.ck.get(base + ".weight")


def load_hc(mod, m, pfx):
    mod.hc_norm.weight.data = m.ck.get(pfx + ".hc_norm.weight").float().to(BF)
    mod.input_mix_weight_down.weight.data = m.ck.get(pfx + ".input_mix_weight_down.weight")
    mod.input_mix_weight_up.weight.data = m.ck.get(pfx + ".input_mix_weight_up.weight")
    mod.block_inject_weight.weight.data = m.ck.get(pfx + ".block_inject_weight.weight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="p2")
    a = ap.parse_args()
    g = Golden(a.goldens)
    cfgd = json.load(open(os.path.join(a.model, "config.json")))["text_config"]
    cfgd = {k: v for k, v in cfgd.items() if k not in ("model_type", "mtp", "dtype")}
    cfg = Qwen4ExpTextConfig(**cfgd)
    cfg._attn_implementation = "eager"
    torch.set_default_dtype(BF)
    m = RefModel(a.model, "cpu", mx_act=False, a4=False)
    p = a.prompt
    tk = g.tok(p)
    T = len(tk["input_ids"])
    ids = torch.tensor(tk["input_ids"])[None]

    # ---- HC mix (layer 0 attn) ------------------------------------------------------------------------------------
    X = torch.from_numpy(g.get(p, "c0/L00.attn_hc.state_in")[0]).to(BF)
    hc = M.Qwen4ExpTextGatedResidual(cfg).to(BF)
    load_hc(hc, m, P + "layers.0.attn_hyper_connection")
    with torch.no_grad():
        mixed, _, inj = hc(X[None])
    xn, low, blk, injl = m.hc_mix(P + "layers.0.attn_hyper_connection", X)
    rec("hc.block_input", blk, mixed[0], 5e-3)
    rec("hc.injection_weights", 2 * torch.sigmoid(injl.float() / 4), inj[0], 5e-3)

    # ---- GDN layer 0 ---------------------------------------------------------------------------------------------------
    B = torch.from_numpy(g.get(p, "c0/L00.attn_hc.block_input")[0]).to(BF)
    gd = M.Qwen4ExpTextGatedDeltaNet(cfg, 0).to(BF)
    q = P + "layers.0.linear_attn."
    for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
        getattr(gd, n).weight.data = dq_linear(m, q + n)
    gd.conv1d.weight.data = m.ck.get(q + "conv1d.weight")
    gd.A_log.data = m.ck.get(q + "A_log")
    gd.dt_bias.data = m.ck.get(q + "dt_bias")
    gd.norm.weight.data = m.ck.get(q + "norm.weight")
    with torch.no_grad():
        try:
            hf = gd(B[None])
        except Exception as e:  # noqa
            hf = None
            res.append(dict(name="gdn", ok=False, error=repr(e)))
            print("gdn HF forward failed:", repr(e))
    if hf is not None:
        m.reset()
        ours = m.gdn(0, B)
        # HF RMSNormGated rounds to bf16 before the multiply (see plan 1.2) so HF is not the oracle for the norm: loose gate
        rec("gdn.out (HF norm order differs, see plan 1.2)", ours, hf[0], 2e-2)

    # ---- MoE block layer 3 (unquantised experts) ----------------------------------------------------------------------
    B = torch.from_numpy(g.get(p, "c0/L03.mlp_hc.block_input")[0]).to(BF)
    mo = M.Qwen4ExpTextSparseMoeBlock(cfg).to(BF)
    mp = P + "layers.3.mlp."
    mo.gate.weight.data = m.ck.get(mp + "gate.weight")
    mo.shared_expert.gate_proj.weight.data = m.ck.get(mp + "shared_expert.gate_proj.weight")
    mo.shared_expert.up_proj.weight.data = m.ck.get(mp + "shared_expert.up_proj.weight")
    mo.shared_expert.down_proj.weight.data = m.ck.get(mp + "shared_expert.down_proj.weight")
    mo.shared_expert_gate.weight.data = m.ck.get(mp + "shared_expert_gate.weight")
    E, I, H = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
    gu = torch.empty(E, 2 * I, H, dtype=BF)
    dn = torch.empty(E, H, I, dtype=BF)
    for e in range(E):
        b = f"{mp}experts.{e}."
        for j, n in enumerate(("gate_proj", "up_proj")):
            wq = e2m1_decode(m.ck.get(b + n + ".weight"), "cpu")
            sc = m.ck.get(b + n + ".weight_scale").float()
            gu[e, j * I:(j + 1) * I] = ((wq.view(I, -1, 16) * sc.unsqueeze(-1)).view(I, H) * float(m.ck.get(b + n + ".weight_scale_2"))).to(BF)
        wq = e2m1_decode(m.ck.get(b + "down_proj.weight"), "cpu")
        sc = m.ck.get(b + "down_proj.weight_scale").float()
        dn[e] = ((wq.view(H, -1, 16) * sc.unsqueeze(-1)).view(H, I) * float(m.ck.get(b + "down_proj.weight_scale_2"))).to(BF)
    mo.experts.gate_up_proj.data = gu
    mo.experts.down_proj.data = dn
    def stable_router_forward(hidden_states, _g=mo.gate):
        hs = hidden_states.reshape(-1, _g.hidden_dim)
        lg = torch.nn.functional.linear(hs, _g.weight)
        pr = torch.softmax(lg, dtype=torch.float, dim=-1)
        srt = torch.sort(pr, dim=-1, descending=True, stable=True)  # tie-break to the lowest id, as the vLLM kernel (ties are frequent in bf16 logits)
        v, ix = srt.values[:, :_g.top_k], srt.indices[:, :_g.top_k]
        v = v / v.sum(-1, keepdim=True)
        return lg, v.to(lg.dtype), ix

    mo.gate.forward = stable_router_forward
    with torch.no_grad():
        hf = mo(B[None])[0]
    routed, shared, gl = m.moe(3, B)
    ours = (routed.float() + torch.sigmoid(gl.float()) * shared.float()).to(BF)
    rec("moe.block (HF casts router weights to bf16)", ours, hf, 1e-2)

    # ---- PLE hash ids + gate/conv (embedding table stubbed with the checkpoint rows) -------------------------------------
    m.load_ple_tables()
    ple = M.Qwen4ExpTextPLELayer(cfg, 1, 0)
    gid_ours = None
    ids_t = ids[0]
    m.reset()
    # hash ids: reuse ref_forward's code path through a tapped call
    X1 = torch.from_numpy(g.get(p, "c0/L01.ple.in")[0]).to(BF)
    m.tap = True
    m.taps = {}
    m.ple_layer(X1, ids_t, torch.arange(T))
    m.tap = False
    gid_ours = m.taps["ple.ids"]

    class IdsOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, ngram_ids):
            return ngram_ids.double().unsqueeze(-1)

    emb = ple.ple_embedding
    emb.ngram_embedding = IdsOnly()
    with torch.no_grad():
        hf_ids = emb(ids, None)  # [1,T,16] float64 of the ids
    ok = bool(torch.equal(hf_ids[0].long(), gid_ours))
    res.append(dict(name="ple.hash_ids_equal_HF", ok=ok))
    print("ple hash ids equal HF:", ok)
    buf_ok = [int(x) for x in emb.layer_multipliers] == m.ple["mult"] and [int(x) for x in emb.ngram_heads_vocab_sizes] == m.ple["sizes"] \
        and [int(x) for x in emb.ngram_heads_offsets] == m.ple["offs"]
    res.append(dict(name="ple.hf_buffers_equal_checkpoint", ok=bool(buf_ok)))
    print("HF-computed PLE buffers equal checkpoint buffers:", buf_ok)

    class RowsStub(torch.nn.Module):
        def __init__(self, rows):
            super().__init__()
            self.rows = rows

        def forward(self, input_ids, cache, **kw):
            return self.rows

    rows = m.taps["ple.ngram_embedding"][None]
    pl = P + "layers.1.ple."
    ple.ple_embedding = RowsStub(rows)
    ple.key_proj.weight.data = m.ck.get(pl + "key_proj.weight")
    ple.value_proj.weight.data = m.ck.get(pl + "value_proj.weight")
    ple.conv1d.weight.data = m.ck.get(pl + "conv1d.weight")
    for n in ("norm_key", "norm_query", "norm_conv"):
        getattr(ple, n).weight.data = m.ck.get(pl + n + ".weight")
    ple = ple.to(BF)
    with torch.no_grad():
        try:
            hf = ple(X1[None], ids, None)
            rec("ple.out_delta (gate, conv)", m.taps["ple.out_delta"], hf[0], 1e-2)
        except Exception as e:  # noqa
            res.append(dict(name="ple.gate_conv", ok=False, error=repr(e)))
            print("PLE HF forward failed:", repr(e))

    # ---- QSA attention + indexer layer 3 ------------------------------------------------------------------------------
    Bq = torch.from_numpy(g.get(p, "c0/L03.attn_hc.block_input")[0]).to(BF)
    at = M.Qwen4ExpTextAttention(cfg, 3).to(BF)
    s = P + "layers.3.self_attn."
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        getattr(at, n).weight.data = dq_linear(m, s + n)
    at.q_norm.weight.data = m.ck.get(s + "q_norm.weight")
    at.k_norm.weight.data = m.ck.get(s + "k_norm.weight")
    at.indexer.index_qk_proj.weight.data = m.ck.get(s + "indexer.index_qk_proj.weight")
    at.indexer.q_layernorm.weight.data = m.ck.get(s + "indexer.q_layernorm.weight")
    at.indexer.k_layernorm.weight.data = m.ck.get(s + "indexer.k_layernorm.weight")
    rot = M.Qwen4ExpTextRotaryEmbedding(cfg)
    pos = torch.arange(T)[None]
    try:
        cos, sin = rot(Bq[None], pos[None].expand(3, 1, T))
        mask = torch.arange(T + 1)
        with torch.no_grad():
            hf, _ = at(Bq[None], (cos, sin), attention_mask=mask)
        m.reset()
        ours = m.qsa(3, Bq, torch.arange(T))
        rec("qsa.attn_out (dense regime, T<2052)", ours, hf[0], 1e-2)
    except Exception as e:  # noqa
        res.append(dict(name="qsa", ok=False, error=repr(e)))
        import traceback; traceback.print_exc()
        print("QSA HF forward failed:", repr(e))

    json.dump(res, open(a.out, "w"), indent=1)
    bad = [r for r in res if not r["ok"]]
    print(f"HF cross-check: {len(res)} checks, {len(bad)} failing")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
