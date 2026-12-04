#!/usr/bin/env python3
"""Layer-streaming PyTorch reference forward of qwen4_moe (local-inference-lab/Qwen4-35B-A3B-NVFP4), docs/qwen4_plan.md Q1.

One layer's tensors are read from the safetensors shards (mmap), dequantised, used and dropped: peak memory is a few GB
(experts are dequantised one at a time). Quantiser semantics follow the Qwen4 vLLM
image (third_party/ref_qwen4/vllm_image):
  * MXFP8 dense linears are W8A8: weights dequantised exactly (e4m3 * 2^(s-127)), activations quantised per 32 block
    (`scale = 2^clamp(ceil(log2(amax/448)))`, e4m3 RN) and dequantised, GEMM in fp32 accumulation, bf16 output.
  * BF16 linears (router, shared expert, in_proj_a/b, indexer, MTP, lm_head, HC) are plain bf16 GEMMs.
  * Routed experts are NVFP4 W4A4: activations quantised per 16 block with the static per-expert global scale
    1/input_scale (vLLM ref_nvfp4_quant), weights fp4 * e4m3 block scale, fp32 accumulate, alpha = weight_scale_2 * input_scale.
  * The shared expert is deferred into the HC combine (image nvidia/model.py `defer_shared_add`): the state is
    bf16(res + fp32(routed + sigmoid(gate) * shared) * 2 sigmoid(inj/4)) with a single rounding.
  * PLE rows are FP8 E4M3 x BF16 scalar: bf16(bf16(e4m3) * bf16(weight_scale)).
  * KV is bf16 by default; kv_fp8=True stores bf16(x)/k_scale as e4m3, Q as unit-scale e4m3, scores * (head_dim^-0.5 * k_scale),
    output * v_scale (image nvidia/ops/qsa.py).
Usage as a library (class RefModel) or `ref_forward.py --model DIR --ids 1,2,3 --new 8`.
"""
import argparse
import json
import math
import mmap
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schema  # noqa: E402

P = schema.P
BF = torch.bfloat16
F32 = torch.float32


# ----------------------------------------------------------------------------------------------------------------------
# checkpoint access
# ----------------------------------------------------------------------------------------------------------------------
_TORCH_DT = {"BF16": BF, "F32": F32, "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "I64": torch.int64}


class Ckpt:
    def __init__(self, model_dir):
        self.dir = model_dir
        self.hdr, self.index = schema.read_headers(model_dir)
        self.mm = {}

    def _mm(self, f):
        if f not in self.mm:
            fh = open(os.path.join(self.dir, f), "rb")
            self.mm[f] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_COPY)
        return self.mm[f]

    def has(self, name):
        return name in self.hdr

    def get(self, name, device="cpu"):
        dt, shape, f, off, nb = self.hdr[name]
        t = torch.frombuffer(self._mm(f), dtype=torch.uint8, count=nb, offset=off)
        t = t.view(_TORCH_DT[dt]).reshape(shape)
        return t.to(device) if device != "cpu" else t.clone()


# ----------------------------------------------------------------------------------------------------------------------
# numerics helpers
# ----------------------------------------------------------------------------------------------------------------------
def gemma_rms_grouped(x, w, groups, eps=1e-6):
    """x [T, G*D] bf16, w f32 [G*D]: fp32 `y = x*rsqrt(mean(x^2)+eps); y += y*w` per group, bf16 out."""
    T = x.shape[0]
    xf = x.float().view(T, groups, -1)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    y = y + y * w.float().view(groups, -1)
    return y.reshape(T, -1).to(BF)


def rms_gemma(x, w, eps=1e-6):
    """x [..., D] (1 + w) RMSNorm, fp32 math, bf16 out (w bf16 [D])."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    y = y + y * w.float()
    return y.to(BF)


def mxfp8_qdq(x):
    """Activation quantise-dequantise exactly as vLLM `_mxfp8_e4m3_quantize_torch` + dequant (x bf16 [T,K])."""
    T, K = x.shape
    xb = x.float().view(T, K // 32, 32)
    amax = xb.abs().amax(-1).clamp(min=torch.finfo(F32).tiny)
    sb = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    descale = torch.exp2(sb - 127.0)
    q = (xb / descale.unsqueeze(-1)).view(T, K).to(torch.float8_e4m3fn)
    return (q.float().view(T, K // 32, 32) * descale.unsqueeze(-1)).view(T, K).to(BF)


def mxfp8_dequant_w(w, s):
    N, K = w.shape
    return (w.float().view(N, K // 32, 32) * torch.exp2(s.float() - 127.0).unsqueeze(-1)).view(N, K).to(BF)


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def e2m1_decode(u8, dev):
    """u8 [N, K/2] -> float32 [N, K] (low nibble first)."""
    lut = _E2M1.to(dev)
    lo = (u8 & 0xF).long()
    hi = (u8 >> 4).long()
    v = torch.stack([lut[lo & 7] * torch.where(lo & 8 > 0, -1.0, 1.0), lut[hi & 7] * torch.where(hi & 8 > 0, -1.0, 1.0)], -1)
    return v.reshape(u8.shape[0], -1)


def cast_to_fp4(x):
    """vLLM nvfp4_emulation_utils.cast_to_fp4 (RN-even bins)."""
    sign = torch.sign(x)
    x = torch.abs(x)
    x[(x >= 0.0) & (x <= 0.25)] = 0.0
    x[(x > 0.25) & (x < 0.75)] = 0.5
    x[(x >= 0.75) & (x <= 1.25)] = 1.0
    x[(x > 1.25) & (x < 1.75)] = 1.5
    x[(x >= 1.75) & (x <= 2.5)] = 2.0
    x[(x > 2.5) & (x < 3.5)] = 3.0
    x[(x >= 3.5) & (x <= 5.0)] = 4.0
    x[x > 5.0] = 6.0
    return x * sign


def nvfp4_act_quant(x, gs):
    """x bf16 [M,K] -> (fp4 values f32 [M,K], block scale f32 [M,K/16] (e4m3-rounded)), vLLM ref_nvfp4_quant with global scale gs."""
    M, K = x.shape
    xb = x.float().view(M, K // 16, 16)
    vec_max = xb.abs().amax(-1, keepdim=True)
    scale = (gs * (vec_max * (1.0 / 6.0))).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    rcp = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / (scale * (1.0 / gs)).clamp(min=1e-30))
    out_scale = torch.where(vec_max == 0, torch.zeros_like(rcp), rcp)
    scaled = torch.clamp(xb * out_scale, -6.0, 6.0).reshape(M, K)
    return cast_to_fp4(scaled), scale.squeeze(-1)


def f32_mm(a, b):
    """a [M,K] @ b[N,K]^T in fp32 (no TF32)."""
    return torch.matmul(a.float(), b.float().t())


def lin(x, w):
    """BF16 linear, bf16 out (fp32 accumulate on both devices)."""
    return F.linear(x, w)


# ----------------------------------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------------------------------
class RefModel:
    def __init__(self, model_dir, device="cuda", mx_act=True, a4=True, kv_fp8=False, verbose=False):
        self.dir = model_dir
        self.ck = Ckpt(model_dir)
        self.cfg = json.load(open(os.path.join(model_dir, "config.json")))
        t = self.cfg["text_config"]
        self.t = t
        self.dev = device
        self.mx_act, self.a4, self.kv_fp8 = mx_act, a4, kv_fp8
        self.H, self.S, self.L = t["hidden_size"], t["hc_count"], t["num_hidden_layers"]
        self.eps = t["rms_norm_eps"]
        self.is_attn = [x == "full_attention" for x in t["layer_types"]]
        self.nq, self.nkv, self.hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
        self.E, self.topk = t["num_experts"], t["num_experts_per_tok"]
        self.I = t["moe_intermediate_size"]
        self.eos = t["eos_token_id"] if isinstance(t["eos_token_id"], int) else t["eos_token_id"][0]
        self.theta = float(t["rope_parameters"]["rope_theta"])
        self.rot = int(self.hd * t["rope_parameters"]["partial_rotary_factor"])
        self.verbose = verbose
        self.taps = {}  # name -> tensor, filled when self.tap is True
        self.tap = False
        self.ple = None
        self.reset()

    # -- state ----------------------------------------------------------------------------------------------------
    def reset(self):
        self.gdn_state = {}
        self.kv = {}
        self.ple_hist = None  # (token context [2], conv hist [8192, 9] bf16)
        self.pos = 0

    def _t(self, name):
        return self.ck.get(name, self.dev)

    def rec(self, name, x):
        if self.tap:
            self.taps[name] = x.detach().clone()

    # -- linears ---------------------------------------------------------------------------------------------------
    def linear(self, base, x, act_quant=True):
        """base e.g. model.language_model.layers.0.linear_attn.in_proj_qkv; MXFP8 if a weight_scale tensor exists."""
        if self.ck.has(base + ".weight_scale") and self.ck.hdr[base + ".weight_scale"][0] == "U8":
            w = mxfp8_dequant_w(self._t(base + ".weight"), self._t(base + ".weight_scale"))
            xin = mxfp8_qdq(x) if (self.mx_act and act_quant) else x
            return F.linear(xin, w)
        return F.linear(x, self._t(base + ".weight"))

    # -- hyperconnection --------------------------------------------------------------------------------------------
    def hc_mix(self, pfx, X, inject=True):
        T = X.shape[0]
        w_norm = self._t(pfx + ".hc_norm.weight").float()
        xn = gemma_rms_grouped(X, w_norm, self.S, self.eps)
        d = F.linear(xn, self._t(pfx + ".input_mix_weight_down.weight"))
        low = (F.silu(d.float() / 4.0)).to(BF)
        g = F.linear(low, self._t(pfx + ".input_mix_weight_up.weight"))
        blk = (torch.sigmoid(g.float()) * xn.float()).view(T, self.S, -1).sum(1) / self.S
        blk = blk.to(BF)
        inj = F.linear(xn, self._t(pfx + ".block_inject_weight.weight")) if inject else None
        return xn, low, blk, inj

    def combine(self, X, out, inj):
        T = X.shape[0]
        w = 2.0 * torch.sigmoid(inj.float() / self.S)  # [T,S]
        r = X.float().view(T, self.S, -1) + out.float().unsqueeze(1) * w.unsqueeze(-1)
        return r.reshape(T, -1).to(BF)

    # -- rope -------------------------------------------------------------------------------------------------------
    def rope_cs(self, pos):
        inv = 1.0 / (self.theta ** (torch.arange(0, self.rot, 2, device=self.dev, dtype=F32) / self.rot))
        fr = pos.float()[:, None] * inv[None, :]
        return torch.cos(fr), torch.sin(fr)  # [T, rot/2]

    def rope(self, x, pos):
        """x [T, h, D] bf16 (already normed): neox rotation of the first `rot` dims in fp32, bf16 out."""
        c, s = self.rope_cs(pos)
        c, s = c[:, None, :], s[:, None, :]
        r = self.rot // 2
        xf = x.float()
        x1, x2 = xf[..., :r], xf[..., r:2 * r]
        o1 = x1 * c - x2 * s
        o2 = x2 * c + x1 * s
        return torch.cat([o1, o2, xf[..., 2 * r:]], -1).to(BF)

    # -- GDN --------------------------------------------------------------------------------------------------------
    def gdn(self, L, x):
        t = self.t
        p = f"{P}layers.{L}.linear_attn"
        T = x.shape[0]
        nk, nv, dk = t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"]
        qkv = self.linear(p + ".in_proj_qkv", x)
        z = self.linear(p + ".in_proj_z", x)
        b = F.linear(x, self._t(p + ".in_proj_b.weight"))
        a = F.linear(x, self._t(p + ".in_proj_a.weight"))
        self.rec(f"L{L:02d}.gdn.qkv", qkv)
        cw = self._t(p + ".conv1d.weight").squeeze(1)  # [C,4] bf16
        C = cw.shape[0]
        st = self.gdn_state.get(L)
        if st is None:
            conv_hist = torch.zeros(3, C, dtype=BF, device=self.dev)
            S = torch.zeros(nv, dk, dk, dtype=F32, device=self.dev)
        else:
            conv_hist, S = st
        full = torch.cat([conv_hist, qkv], 0)  # [3+T, C]
        acc = torch.zeros(T, C, dtype=F32, device=self.dev)
        for k in range(4):  # each bf16*bf16 product rounded to bf16, fp32 accumulate
            acc += (full[k:k + T].float() * cw[:, k].float()).to(BF).float()
        conv = F.silu(acc).to(BF)
        new_hist = full[-3:].clone()
        self.rec(f"L{L:02d}.gdn.conv_out", conv)
        q = conv[:, :nk * dk].float().view(T, nk, dk)
        k_ = conv[:, nk * dk:2 * nk * dk].float().view(T, nk, dk)
        v = conv[:, 2 * nk * dk:].float().view(T, nv, dk)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (dk ** -0.5)
        k_ = k_ * torch.rsqrt(k_.pow(2).sum(-1, keepdim=True) + 1e-6)
        rep = nv // nk
        q = q.repeat_interleave(rep, 1)
        k_ = k_.repeat_interleave(rep, 1)
        A = self._t(p + ".A_log").float()
        dtb = self._t(p + ".dt_bias").float()
        g = -torch.exp(A) * F.softplus(a.float() + dtb)  # [T,nv]
        beta = torch.sigmoid(b.float())
        eg = torch.exp(g)
        out = torch.empty(T, nv, dk, dtype=F32, device=self.dev)
        for i in range(T):
            S = S * eg[i][:, None, None]
            kv = torch.einsum("hkv,hk->hv", S, k_[i])
            delta = (v[i] - kv) * beta[i][:, None]
            S = S + k_[i][:, :, None] * delta[:, None, :]
            out[i] = torch.einsum("hkv,hk->hv", S, q[i])
        self.gdn_state[L] = (new_hist, S)
        core = out.to(BF)  # [T,nv,dk]
        self.rec(f"L{L:02d}.gdn.core_out_prenorm", core.reshape(T, -1))
        nw = self._t(p + ".norm.weight").float()
        cf = core.float()
        y = cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + self.eps) * nw * torch.sigmoid(z.float().view(T, nv, dk))
        y = y.to(BF).reshape(T, -1)
        self.rec(f"L{L:02d}.gdn.out_proj_in", y)
        return self.linear(p + ".out_proj", y)

    # -- QSA --------------------------------------------------------------------------------------------------------
    def qsa(self, L, x, pos, mtp=False):
        t = self.t
        p = f"{P}layers.{L}.self_attn" if not mtp else "mtp.layers.0.self_attn"
        T = x.shape[0]
        nq, nkv, hd = self.nq, self.nkv, self.hd
        qg = self.linear(p + ".q_proj", x) if not mtp else F.linear(x, self._t(p + ".q_proj.weight"))
        k = self.linear(p + ".k_proj", x) if not mtp else F.linear(x, self._t(p + ".k_proj.weight"))
        v = self.linear(p + ".v_proj", x) if not mtp else F.linear(x, self._t(p + ".v_proj.weight"))
        iq = F.linear(x, self._t(p + ".indexer.index_qk_proj.weight"))  # [T,640]
        qg = qg.view(T, nq, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:]
        qn = rms_gemma(q, self._t(p + ".q_norm.weight"), self.eps)
        kn = rms_gemma(k.view(T, nkv, hd), self._t(p + ".k_norm.weight"), self.eps)
        q = self.rope(qn, pos)
        k = self.rope(kn, pos)
        v = v.view(T, nkv, hd)
        self.rec(f"L{L:02d}.attn.q", q)
        self.rec(f"L{L:02d}.attn.gate", gate.contiguous())
        self.rec(f"L{L:02d}.attn.k", k)
        self.rec(f"L{L:02d}.attn.v", v)
        # indexer
        ih, ihd = t["indexer_n_heads"], t["indexer_head_dim"]
        iqq = rms_gemma(iq[:, :ih * ihd].view(T, ih, ihd), self._t(p + ".indexer.q_layernorm.weight"), self.eps)
        iqq = self.rope(iqq, pos)
        raw = iq[:, ih * ihd:].contiguous()  # [T,128]
        key = f"mtp" if mtp else L
        kv = self.kv.get(key)
        if kv is None:
            kv = dict(k=k[:0], v=v[:0], raw=raw[:0], pos=pos[:0])
        kv = dict(k=torch.cat([kv["k"], k]), v=torch.cat([kv["v"], v]), raw=torch.cat([kv["raw"], raw]), pos=torch.cat([kv["pos"], pos]))
        self.kv[key] = kv
        Tk = kv["k"].shape[0]
        G = t["indexer_compress_ratio"]
        nb = Tk // G
        sel = None
        if nb > 0:
            kb = kv["raw"][:nb * G].float().view(nb, G, ihd).mean(1).to(BF)
            kb = rms_gemma(kb, self._t(p + ".indexer.k_layernorm.weight"), self.eps)
            kb = self.rope(kb[:, None, :], kv["pos"][:nb * G:G])[:, 0, :]  # rope at group start
            sc = torch.einsum("thd,bd->thb", iqq.float(), kb.float()).relu().sum(1)  # [T,nb]
            qpos = pos  # absolute query index == pos for text
            complete = (qpos + 1) // G  # groups complete at this query
            bidx = torch.arange(nb, device=self.dev)
            sc = sc.masked_fill(bidx[None, :] >= complete[:, None], float("-inf"))
            budget_g = t["indexer_budget"] // G
            kk = min(budget_g, nb)
            top = torch.topk(sc, kk, dim=-1).indices  # [T,kk] (invalid ones carry -inf)
            valid = torch.gather(sc, 1, top) > float("-inf")
            sel = (top, valid, complete)
            self.rec(f"L{L:02d}.attn.topk_blocks", torch.where(valid, top, torch.full_like(top, -1)))
        # attention (mask built per query chunk)
        scale = hd ** -0.5
        kk_ = kv["k"]
        vv_ = kv["v"]
        ks = vs = 1.0
        if self.kv_fp8:
            ks = float(self._t(f"{P}layers.{L}.self_attn.k_proj.k_scale")) if not mtp else 1.0
            vs = float(self._t(f"{P}layers.{L}.self_attn.v_proj.v_scale")) if not mtp else 1.0
            kk_ = (kk_.float() / ks).to(torch.float8_e4m3fn).float()
            vv_ = (vv_.float() / vs).to(torch.float8_e4m3fn).float()
            qa = q.float().to(torch.float8_e4m3fn).float()
            scale = scale * ks
        else:
            qa = q.float()
            kk_, vv_ = kk_.float(), vv_.float()
        outs = []
        rep = nq // nkv
        tk_idx = torch.arange(Tk, device=self.dev)
        CH = 256
        for s0 in range(0, T, CH):
            s1 = min(T, s0 + CH)
            qp = pos[s0:s1]
            allow = tk_idx[None, :] <= qp[:, None]  # causal
            if sel is not None:
                top, valid, complete = sel
                m = torch.zeros(s1 - s0, nb + 1, dtype=torch.bool, device=self.dev)
                m.scatter_(1, torch.where(valid[s0:s1], top[s0:s1], torch.full_like(top[s0:s1], nb)), True)
                m = m[:, :nb]
                tok_ok = m[:, (tk_idx // G).clamp(max=nb - 1)] & ((tk_idx // G)[None, :] < nb)
                tail = tk_idx[None, :] >= (complete[s0:s1, None] * G)  # open-group tokens (<= qpos by causality)
                allow = allow & (tok_ok | tail)
            qh = qa[s0:s1]  # [t,nq,hd]
            sc_ = torch.einsum("tgrd,sgd->tgrs", qh.view(s1 - s0, nkv, rep, hd), kk_) * scale
            sc_ = sc_.masked_fill(~allow[:, None, None, :], float("-inf"))
            pr = torch.softmax(sc_, -1)
            o = torch.einsum("tgrs,sgd->tgrd", pr, vv_) * vs
            outs.append(o.reshape(s1 - s0, nq, hd))
        o = torch.cat(outs, 0).to(BF)
        o = (o.float() * torch.sigmoid(gate.float())).to(BF).reshape(T, -1)
        self.rec(f"L{L:02d}.attn.o_proj_in", o)
        return self.linear(p + ".o_proj", o) if not mtp else F.linear(o, self._t(p + ".o_proj.weight"))

    # -- MoE --------------------------------------------------------------------------------------------------------
    def moe(self, L, x, mtp=False):
        p = f"{P}layers.{L}.mlp" if not mtp else "mtp.layers.0.mlp"
        T = x.shape[0]
        logits = F.linear(x, self._t(p + ".gate.weight"))  # bf16 [T,E]
        self.rec(f"L{L:02d}.router_logits", logits)
        pr = torch.softmax(logits.float(), -1)
        srt = torch.sort(pr, dim=-1, descending=True, stable=True)  # ties -> lowest expert id (as the vLLM kernel)
        w, ids = srt.values[:, :self.topk], srt.indices[:, :self.topk]
        w = w / w.sum(-1, keepdim=True)
        self.rec(f"L{L:02d}.router_topk_ids", ids.int())
        self.rec(f"L{L:02d}.router_topk_weights", w)
        routed = torch.zeros(T, self.H, dtype=F32, device=self.dev)
        if mtp:
            gu = self._t(p + ".experts.gate_up_proj")
            dn = self._t(p + ".experts.down_proj")
        for e in torch.unique(ids).tolist():
            rows, slot = torch.nonzero(ids == e, as_tuple=True)
            xe = x[rows]
            if mtp:
                gg = F.linear(xe, gu[e])
                g_, u_ = gg[:, :self.I], gg[:, self.I:]
                h = (F.silu(g_.float()) * u_.float()).to(BF)
                y = F.linear(h, dn[e])
            else:
                y = self.expert_nvfp4(f"{p}.experts.{e}", xe)
            routed.index_add_(0, rows, y.float() * w[rows, slot][:, None])
        routed = routed.to(BF)
        # shared expert (BF16), kept ungated for the deferred combine
        g = F.linear(x, self._t(p + ".shared_expert.gate_proj.weight"))
        u = F.linear(x, self._t(p + ".shared_expert.up_proj.weight"))
        h = F.silu(g) * u  # bf16 ops: silu rounded to bf16, product rounded
        shared = F.linear(h, self._t(p + ".shared_expert.down_proj.weight"))
        gl = F.linear(x, self._t(p + ".shared_expert_gate.weight"))  # [T,1]
        self.rec(f"L{L:02d}.moe.routed", routed)
        self.rec(f"L{L:02d}.moe.shared_raw", shared)
        self.rec(f"L{L:02d}.moe.shared_gate_logit", gl)
        return routed, shared, gl

    def expert_nvfp4(self, b, xe):
        dev = self.dev
        ws2 = {n: float(self._t(f"{b}.{n}.weight_scale_2")) for n in ("gate_proj", "up_proj", "down_proj")}
        ins = {n: float(self._t(f"{b}.{n}.input_scale")) for n in ("gate_proj", "up_proj", "down_proj")}
        assert ws2["gate_proj"] == ws2["up_proj"] and ins["gate_proj"] == ins["up_proj"]

        def wdq(n):
            wq = e2m1_decode(self._t(f"{b}.{n}.weight"), dev)
            sc = self._t(f"{b}.{n}.weight_scale").float()
            return (wq.view(wq.shape[0], -1, 16) * sc.unsqueeze(-1)).view(wq.shape[0], -1)  # fp4 * e4m3 (exact in bf16)

        W13 = torch.cat([wdq("gate_proj"), wdq("up_proj")], 0)
        if self.a4:
            gs1 = torch.tensor(1.0 / ins["gate_proj"], dtype=F32, device=dev)
            a, sa = nvfp4_act_quant(xe, gs1)
            A = (a.view(a.shape[0], -1, 16) * sa.unsqueeze(-1)).view(a.shape[0], -1)
            y = f32_mm(A, W13) * (ws2["gate_proj"] * ins["gate_proj"])
        else:
            y = f32_mm(xe, W13) * ws2["gate_proj"]
        y = y.to(BF)
        g_, u_ = y[:, :self.I], y[:, self.I:]
        h = (F.silu(g_.float()) * u_.float()).to(BF)
        W2 = wdq("down_proj")
        if self.a4:
            gs2 = torch.tensor(1.0 / ins["down_proj"], dtype=F32, device=dev)
            a, sa = nvfp4_act_quant(h, gs2)
            A = (a.view(a.shape[0], -1, 16) * sa.unsqueeze(-1)).view(a.shape[0], -1)
            o = f32_mm(A, W2) * (ws2["down_proj"] * ins["down_proj"])
        else:
            o = f32_mm(h, W2) * ws2["down_proj"]
        return o.to(BF)

    # -- PLE --------------------------------------------------------------------------------------------------------
    def load_ple_tables(self):
        pl = f"{P}layers.1.ple.ple_embedding."
        self.ple = dict(
            mult=[int(v) for v in self.ck.get(pl + "layer_multipliers")],
            sizes=[int(v) for v in self.ck.get(pl + "ngram_heads_vocab_sizes")],
            offs=[int(v) for v in self.ck.get(pl + "ngram_heads_offsets")],
            scale=self.ck.get(pl + "ngram_embedding.weight_scale").to(BF),
        )
        self.ple_nshard = self.t["split_ngram_parts"]

    def ple_rows(self, gids):
        """gids int64 [N] -> bf16 [N,128] via bf16(bf16(e4m3)*bf16(scale)); rows read straight from the mmapped shards."""
        R = 1250028
        out = torch.empty(len(gids), 128, dtype=BF)
        if not hasattr(self, "_lut"):
            self._lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(BF)
        g = gids.cpu()
        for s in torch.unique(g // R).tolist():
            sel = torch.nonzero(g // R == s, as_tuple=True)[0]
            tab = self._shard(s)
            out[sel] = self._lut[tab[(g[sel] - s * R)].long()]
        return (out.to(self.dev) * self.ple["scale"].to(self.dev)).to(BF)

    def _shard(self, s):
        name = f"{P}layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
        dt, shape, f, off, nb = self.ck.hdr[name]
        return torch.frombuffer(self.ck._mm(f), dtype=torch.uint8, count=nb, offset=off).reshape(shape)

    def ple_layer(self, X, ids, positions):
        """X bf16 [T,4H] -> X + PLE out. ids int64 [T] (the new tokens)."""
        if self.ple is None:
            self.load_ple_tables()
        T = ids.shape[0]
        H, S = self.H, self.S
        pl = f"{P}layers.1.ple."
        hist = self.ple_hist
        if hist is None:
            ctx = torch.full((2,), self.eos, dtype=torch.int64, device=self.dev)
            conv_hist = torch.zeros(9, S * H, dtype=BF, device=self.dev)
        else:
            ctx, conv_hist = hist
        full_ids = torch.cat([ctx, ids.to(self.dev)])  # [2+T]
        # shifts with segment reset at EOS (HF _shift_right_ignore_eos)
        n = full_ids.shape[0]
        posi = torch.arange(n, device=self.dev)
        eos_pos = torch.where(full_ids == self.eos, posi, torch.full_like(posi, -1))
        prev_inc = torch.cummax(eos_pos, 0).values
        prev = torch.cat([torch.full((1,), -1, device=self.dev), prev_inc[:-1]])
        seg_start = prev + 1
        sh = []
        for s in range(self.t["ngram_size"]):
            src = (posi - s).clamp(min=0)
            valid = ((posi - seg_start) >= s) & ((posi - s) >= 0)
            sh.append(torch.where(valid, full_ids[src], torch.full_like(full_ids, self.eos)))
        m = self.ple["mult"]
        sizes = torch.tensor(self.ple["sizes"], dtype=torch.int64, device=self.dev)
        offs = torch.tensor(self.ple["offs"], dtype=torch.int64, device=self.dev)
        hp = self.t["heads_per_ngram"]
        blocks = []
        for ng in (2, 3):
            mixed = sh[0] * m[0]
            for j in range(1, ng):
                mixed = torch.bitwise_xor(mixed, sh[j] * m[j])
            a, b = (ng - 2) * hp, (ng - 1) * hp
            blocks.append(torch.remainder(mixed[:, None], sizes[None, a:b]) + offs[None, a:b])
        gid = torch.cat(blocks, -1)[2:]  # [T,16]
        self.rec("ple.ids", gid)
        rows = self.ple_rows(gid.reshape(-1)).view(T, -1)  # [T,2048]
        self.rec("ple.ngram_embedding", rows)
        key = F.linear(rows, self._t(pl + "key_proj.weight"))
        value = F.linear(rows, self._t(pl + "value_proj.weight"))
        self.rec("ple.kv_proj", torch.cat([key, value], -1))
        key_n = gemma_rms_grouped(key, self._t(pl + "norm_key.weight"), S, self.eps)
        q_n = gemma_rms_grouped(X, self._t(pl + "norm_query.weight"), S, self.eps)
        g = (key_n.float() * q_n.float()).view(T, S, H).sum(-1, keepdim=True) / math.sqrt(H)
        g = g.abs().clamp(min=1e-6).sqrt() * torch.sign(g)
        gv = (torch.sigmoid(g) * value.float().unsqueeze(1)).to(BF).reshape(T, S * H)
        gvn = gemma_rms_grouped(gv, self._t(pl + "norm_conv.weight"), S, self.eps)
        cw = self._t(pl + "conv1d.weight").squeeze(1)  # [C,4]
        seq = torch.cat([conv_hist, gvn], 0)  # [9+T, C]
        acc = torch.zeros(T, S * H, dtype=F32, device=self.dev)
        for k in range(4):  # dilation 3: output t uses rows t, t+3, t+6, t+9 of `seq`
            acc += (seq[3 * k:3 * k + T].float() * cw[:, k].float()).to(BF).float()
        out = (gv.float() + F.silu(acc).to(BF).float()).to(BF)
        self.ple_hist = (full_ids[-2:].clone(), seq[-9:].clone())
        self.rec("ple.out_delta", out)
        return (X.float() + out.float()).to(BF)

    # -- layer / model ----------------------------------------------------------------------------------------------
    def layer(self, L, X, ids, pos):
        p = f"{P}layers.{L}."
        if L == 1:
            self.rec("ple.in", X)
            X = self.ple_layer(X, ids, pos)
            self.rec("ple.out", X)
        self.rec(f"L{L:02d}.attn_hc.state_in", X)
        xn, low, blk, inj = self.hc_mix(p + "attn_hyper_connection", X)
        self.rec(f"L{L:02d}.attn_hc.block_input", blk)
        self.rec(f"L{L:02d}.attn_hc.inj_logits", inj)
        out = self.qsa(L, blk, pos) if self.is_attn[L] else self.gdn(L, blk)
        self.rec(f"L{L:02d}.attn.out", out)
        X1 = self.combine(X, out, inj)
        self.rec(f"L{L:02d}.mlp_hc.state_in", X1)
        xn, low, blk2, inj2 = self.hc_mix(p + "mlp_hyper_connection", X1)
        self.rec(f"L{L:02d}.mlp_hc.block_input", blk2)
        self.rec(f"L{L:02d}.mlp_hc.inj_logits", inj2)
        routed, shared, gl = self.moe(L, blk2)
        T = X.shape[0]
        blk_out = routed.float() + torch.sigmoid(gl.float()) * shared.float()  # fp32, deferred (single rounding below)
        w = 2.0 * torch.sigmoid(inj2.float() / self.S)
        r = X1.float().view(T, self.S, -1) + blk_out.unsqueeze(1) * w.unsqueeze(-1)
        X2 = r.reshape(T, -1).to(BF)
        self.rec(f"L{L:02d}.moe.out", blk_out.to(BF))
        self.rec(f"L{L:02d}.post_state", X2)
        return X2

    def embed(self, ids):
        E = self.ck.get(P + "embed_tokens.weight", "cpu")
        return E[ids.cpu()].to(self.dev)

    def forward(self, ids, start_pos=None):
        """ids int64 [T] new tokens; returns (final hidden [T,H] bf16, logits of the last row bf16 [1,V])."""
        ids = ids.to(self.dev)
        T = ids.shape[0]
        sp = self.pos if start_pos is None else start_pos
        pos = torch.arange(sp, sp + T, device=self.dev)
        e = self.embed(ids)
        self.rec("embed", e)
        X = torch.cat([e] * self.S, -1)
        for L in range(self.L):
            t0 = time.time()
            X = self.layer(L, X, ids, pos)
            if self.verbose:
                print(f"  layer {L} {time.time() - t0:.2f}s", flush=True)
        self.pos = sp + T
        self.rec("final.state", X)
        self.last_state = X
        xn, low, blk, _ = self.hc_mix(P + "hyper_connection_mixer", X, inject=False)
        self.rec("final.mixer_out", blk)
        head = self._t("lm_head.weight")
        logits = F.linear(blk[-1:], head)
        self.rec("logits", logits)
        return blk, logits


    # -- MTP drafter (mtp.* tensors, all BF16) -------------------------------------------------------------------------
    def mtp_forward(self, ids, X4, pos):
        """One draft step as in image nvidia/mtp.py: ids [T] next-token ids, X4 bf16 [T,4H] pre-final-mixer multi-stream state of the
        previous model/draft step, pos [T]. Returns (sample_hidden [T,H], multi_hidden [T,4H]). Own KV under key 'mtp'."""
        T = ids.shape[0]
        H, S = self.H, self.S
        e = self.embed(ids.to(self.dev))
        e = rms_gemma(e, self._t("mtp.pre_fc_norm_embedding.weight"), self.eps)
        e = F.linear(e, self._t("mtp.fc_embedding.weight"))
        h = rms_gemma(X4, self._t("mtp.pre_fc_norm_hidden.weight"), self.eps)  # one norm over the full 4H
        h = F.linear(h.view(T, S, H), self._t("mtp.fc_hidden.weight")).reshape(T, S * H)
        # attn HC combine with prev block output = e and no injection: unit-weight add to every stream, then mix
        X = (h.float().view(T, S, H) + e.float().unsqueeze(1)).reshape(T, S * H).to(BF)
        p = "mtp.layers.0."
        xn, low, blk, inj = self.hc_mix(p + "attn_hyper_connection", X)
        out = self.qsa(self.L, blk, pos, mtp=True)
        X1 = self.combine(X, out, inj)
        xn, low, blk2, inj2 = self.hc_mix(p + "mlp_hyper_connection", X1)
        routed, shared, gl = self.moe(self.L, blk2, mtp=True)
        blk_out = routed.float() + torch.sigmoid(gl.float()) * shared.float()
        w = 2.0 * torch.sigmoid(inj2.float() / S)
        X2 = (X1.float().view(T, S, H) + blk_out.unsqueeze(1) * w.unsqueeze(-1)).reshape(T, S * H).to(BF)
        _, _, sample, _ = self.hc_mix("mtp.hyper_connection_mixer", X2, inject=False)
        return sample, X2

    def logits_of(self, hidden):
        return F.linear(hidden, self._t("lm_head.weight"))

    def generate(self, ids, n_new):
        self.reset()
        blk, lg = self.forward(torch.tensor(ids, dtype=torch.int64))
        out = []
        for _ in range(n_new):
            nxt = int(torch.argmax(lg[0].float()))
            out.append(nxt)
            blk, lg = self.forward(torch.tensor([nxt], dtype=torch.int64))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True, help="comma separated token ids")
    ap.add_argument("--new", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--kv-fp8", action="store_true")
    a = ap.parse_args()
    m = RefModel(a.model, a.device, kv_fp8=a.kv_fp8, verbose=True)
    print(m.generate([int(x) for x in a.ids.split(",")], a.new))


if __name__ == "__main__":
    main()
