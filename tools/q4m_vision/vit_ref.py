#!/usr/bin/env python3
"""Phase V: an independent PyTorch forward of the checkpoint's vision tower (model.visual.*), written from vLLM's Qwen3_VisionTransformer
(third_party/ref_qwen4/vllm_image/vision/vllm/model_executor/models/qwen3_vl.py). Runs in bf16 (the reference's dtype, torch ops) or in fp32 (the
arithmetic the bf16 implementations approximate). Used by q4m_vis_gates.py to place our kernels and vLLM's own output against the fp32 result, and to
localise a difference per block."""
import json
import math
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

H, NH, HD, GRID, MERGE = 1152, 16, 72, 48, 2


def load_visual(model_dir, device="cuda"):
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    by_file = {}
    for k, f in idx.items():
        if k.startswith("model.visual."):
            by_file.setdefault(f, []).append(k)
    W = {}
    for f, keys in by_file.items():
        with safe_open(os.path.join(model_dir, f), framework="pt") as sf:
            for k in keys:
                W[k[len("model.visual."):]] = sf.get_tensor(k).to(device)
    return W


def pos_ids(gh, gw):
    r = torch.arange(gh).view(gh, 1).expand(gh, gw).reshape(gh // MERGE, MERGE, gw // MERGE, MERGE).permute(0, 2, 1, 3).flatten()
    c = torch.arange(gw).view(1, gw).expand(gh, gw).reshape(gh // MERGE, MERGE, gw // MERGE, MERGE).permute(0, 2, 1, 3).flatten()
    return r, c


def pos_embed(E, gh, gw, dtype):
    """bilinear interpolation of the 48 x 48 table, in 2x2 merge order (vLLM's kernel: weights cast to the tower dtype, sum left to right)."""
    dev = E.device
    r, c = pos_ids(gh, gw)
    hs = float(GRID - 1) / float(gh - 1) if gh > 1 else 0.0
    ws = float(GRID - 1) / float(gw - 1) if gw > 1 else 0.0
    hf = r.to(dev).float() * torch.tensor(hs, dtype=torch.float32, device=dev)
    wf = c.to(dev).float() * torch.tensor(ws, dtype=torch.float32, device=dev)
    h0, w0 = hf.floor().long(), wf.floor().long()
    h1, w1 = (h0 + 1).clamp(max=GRID - 1), (w0 + 1).clamp(max=GRID - 1)
    dh, dw = hf - h0.float(), wf - w0.float()
    w11 = dh * dw
    w10 = dh - w11
    w01 = dw - w11
    w00 = 1.0 - dh - w01
    E = E.to(dtype)
    out = w00.to(dtype)[:, None] * E[h0 * GRID + w0] + w01.to(dtype)[:, None] * E[h0 * GRID + w1]
    out = out + w10.to(dtype)[:, None] * E[h1 * GRID + w0]
    out = out + w11.to(dtype)[:, None] * E[h1 * GRID + w1]
    return out


def rope_cos_sin(gh, gw, dev):
    inv = 1.0 / (10000.0 ** (torch.arange(0, 36, 2, dtype=torch.float) / 36))
    t = torch.arange(max(gh, gw), dtype=torch.float)
    fr = torch.einsum("i,j -> ij", t, inv)
    r, c = pos_ids(gh, gw)
    cos = torch.cat([fr.cos()[r], fr.cos()[c]], -1)  # [N, 36]
    sin = torch.cat([fr.sin()[r], fr.sin()[c]], -1)
    return cos.to(dev), sin.to(dev)


def rope(x, cos, sin):
    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


@torch.no_grad()
def vit_forward(W, pv, gh, gw, dtype=torch.bfloat16, eps=1e-6, taps=None, sdpa=True):
    """pv: float32 [gh*gw, 1536] (normalised patches, merge order). Returns [gh*gw/4, 2048] in `dtype`."""
    g = lambda k: W[k].to(dtype)  # noqa: E731
    N = gh * gw
    x = F.linear(pv.to(dtype), g("patch_embed.proj.weight").reshape(H, -1), g("patch_embed.proj.bias"))
    if taps is not None:
        taps["embed"] = x.clone()
    x = x + pos_embed(W["pos_embed.weight"], gh, gw, dtype)
    if taps is not None:
        taps["pos"] = x.clone()
    cos, sin = rope_cos_sin(gh, gw, x.device)
    for L in range(27):
        p = f"blocks.{L}."
        h = F.layer_norm(x, (H,), g(p + "norm1.weight"), g(p + "norm1.bias"), eps)
        qkv = F.linear(h, g(p + "attn.qkv.weight"), g(p + "attn.qkv.bias")).view(N, 3, NH, HD)
        q, k, v = rope(qkv[:, 0], cos, sin), rope(qkv[:, 1], cos, sin), qkv[:, 2]
        if sdpa:
            a = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0))[0]
        else:
            s = (q.transpose(0, 1).float() @ k.transpose(0, 1).float().transpose(1, 2)) / math.sqrt(HD)
            a = (s.softmax(-1) @ v.transpose(0, 1).float()).to(dtype)
        a = a.transpose(0, 1).reshape(N, H)
        x = x + F.linear(a, g(p + "attn.proj.weight"), g(p + "attn.proj.bias"))
        h = F.layer_norm(x, (H,), g(p + "norm2.weight"), g(p + "norm2.bias"), eps)
        m = F.gelu(F.linear(h, g(p + "mlp.linear_fc1.weight"), g(p + "mlp.linear_fc1.bias")), approximate="tanh")
        x = x + F.linear(m, g(p + "mlp.linear_fc2.weight"), g(p + "mlp.linear_fc2.bias"))
        if taps is not None:
            taps[f"block{L}"] = x.clone()
    h = F.layer_norm(x, (H,), g("merger.norm.weight"), g("merger.norm.bias"), eps).view(N // 4, 4 * H)
    y = F.linear(F.gelu(F.linear(h, g("merger.linear_fc1.weight"), g("merger.linear_fc1.bias"))), g("merger.linear_fc2.weight"), g("merger.linear_fc2.bias"))
    if taps is not None:
        taps["out"] = y.clone()
    return y
