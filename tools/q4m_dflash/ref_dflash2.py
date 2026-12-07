"""CPU reference of the DFlash2 block drafter for Qwen4-35B-A3B (S0 of docs/qwen4_dflash_plan.md).

Written from the vLLM sources saved in third_party/ref_qwen4/vllm_image/dflash2/ (see its README):
  model_executor/models/qwen3_dflash.py   context K/V precompute, attention layer, final norm
  model_executor/models/qwen3_dflash2.py  grouped conv, decoder layer, candidate selector, score edges
  v1/worker/gpu/spec_decode/dflash/speculator.py   query layout (fill-in: anchor + MASK rows), positions
  v1/worker/gpu/spec_decode/dflash2/speculator.py  candidate head, selector walk
  model_executor/layers/logits_processor.py        get_top_k_tokens
Only torch (CPU) and safetensors are needed.  Every function works in fp32 by default (weights are stored BF16 in
the checkpoint and widened on load); pass dtype=torch.bfloat16 to load() to keep them narrow.

What is NOT in the checkpoint and therefore an input here:
  * the main model's embedding table (the anchor row and the <|MASK|> row) and lm_head ([vocab, 2048]);
  * the tap rows (5 x 2048 per committed row, see docs/qwen4_dflash_plan.md section 1.2 and S0-b in qwen4_results.md).

Conventions (all checked against the vLLM source, line numbers in the docstrings are of the saved copies):
  * positions: the context rows carry the positions of the committed rows; the query block carries
    p+1 .. p+k+1 where p is the position of the last committed row (dflash/speculator.py _prepare_dflash_inputs_kernel:
    query_pos = last_valid_pos + 1 + query_off).  Row 0 of the query block is the anchor token (the sampled bonus
    token), rows 1..k are <|MASK|>.
  * the draft KV cache is keyed by position.  The context step writes K/V at the committed positions, the query pass
    writes K/V at the query positions (overwriting whatever was there), then attention for the query rows reads every
    cached key with  q_pos - 2048 < k_pos <= q_pos  (flash-attn window (W-1, 0), W = 2048, the key itself counts).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from safetensors import safe_open


# --------------------------------------------------------------------------------------------------------- config
@dataclass
class Cfg:
    hidden: int = 2048
    layers: int = 5
    heads: int = 16
    kv_heads: int = 2
    head_dim: int = 128
    inter: int = 6144
    eps: float = 1e-6
    window: int = 2048
    rope_theta: float = 1e7
    vocab: int = 248320
    n_taps: int = 5
    mask_token_id: int = 248077
    conv_taps: int = 2
    conv_group: int = 16
    sel_rank: int = 256
    sel_top_k: int = 16
    output_multiplier: float = 1.0
    target_layer_ids: tuple = (19, 23, 27, 31, 35)

    @staticmethod
    def from_json(path: str) -> "Cfg":
        j = json.load(open(path))
        d = j["dflash_config"]
        assert j["is_causal"] and all(t == "sliding_attention" for t in j["layer_types"])
        assert j["rope_parameters"]["rope_type"] == "default" and j["rope_parameters"]["partial_rotary_factor"] == 1.0
        assert j["is_neox_style"] and not j["attention_bias"] and not d.get("attention_sink_bias")
        assert d.get("attention_value_scale") is None and not d.get("final_logit_softcapping")
        assert j["hidden_act"] == "silu" and not j["use_gemma_norm"]
        return Cfg(hidden=j["hidden_size"], layers=j["num_hidden_layers"], heads=j["num_attention_heads"],
                   kv_heads=j["num_key_value_heads"], head_dim=j["head_dim"], inter=j["intermediate_size"],
                   eps=j["rms_norm_eps"], window=j["sliding_window"], rope_theta=float(j["rope_parameters"]["rope_theta"]),
                   vocab=j["vocab_size"], n_taps=len(d["target_layer_ids"]), mask_token_id=d["mask_token_id"],
                   conv_taps=d["conv_kernel_size"], conv_group=d["conv_group_size"], sel_rank=d["selector_rank"],
                   sel_top_k=d["selector_top_k"], output_multiplier=float(d["output_multiplier"]),
                   target_layer_ids=tuple(d["target_layer_ids"]))


def load(ckpt_dir: str, dtype=torch.float32, codebooks: bool = True):
    """Returns (Cfg, dict name -> tensor).  codebooks=False skips the two 254 MB selector codebooks."""
    cfg = Cfg.from_json(os.path.join(ckpt_dir, "config.json"))
    w = {}
    with safe_open(os.path.join(ckpt_dir, "model.safetensors"), "pt", device="cpu") as f:
        for k in f.keys():
            if not codebooks and "codebook" in k:
                continue
            w[k] = f.get_tensor(k).to(dtype)
    return cfg, w


# --------------------------------------------------------------------------------------------------------- primitives
def rms_norm(x, w, eps):
    """RMSNorm as vLLM's native path: fp32 statistics, x * rsqrt(mean(x^2) + eps) * w (layernorm.py RMSNormGated.forward_static)."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * w.float()).to(x.dtype)


def rope_cos_sin(positions, head_dim, theta, dtype=torch.float32):
    """cos / sin [n, head_dim/2] with vLLM's formula (rotary_embedding/base.py _compute_inv_freq / _compute_cos_sin_cache)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
    freqs = torch.einsum("i,j->ij", positions.float(), inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def rope_neox(x, positions, theta):
    """x [n, heads, head_dim], NeoX layout (halves), full rotary."""
    cos, sin = rope_cos_sin(positions, x.shape[-1], theta, x.dtype)
    cos, sin = cos[:, None, :], sin[:, None, :]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def grouped_conv(x, delta, base, block_size, group_size):
    """DFlash2 grouped conv (qwen3_dflash2.py _grouped_conv, triton kernel _dflash2_grouped_conv_kernel).

    x [rows, C]; delta [rows, taps, C/group]; base [taps, C].
    out[r, c] = sum_t (base[t, c] + delta[r, t, c // group]) * x[r - t, c]   for t <= (r % block_size), fp32.
    Written per tap with an explicit row mask (not the same code shape as the vLLM CPU branch)."""
    rows, C = x.shape
    taps = base.shape[0]
    coef = base[None, :, :] + delta.repeat_interleave(group_size, dim=-1)  # [rows, taps, C]
    out = torch.zeros(rows, C, dtype=torch.float32)
    pos = torch.arange(rows) % block_size
    for t in range(taps):
        xs = torch.zeros_like(x, dtype=torch.float32)
        if t == 0:
            xs = x.float()
        else:
            xs[t:] = x[:-t].float()
        valid = (pos >= t).to(torch.float32)[:, None]
        out = out + coef[:, t, :].float() * xs * valid
    return out.to(x.dtype)


def silu_mlp(x, gate_w, up_w, down_w):
    return F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)


# --------------------------------------------------------------------------------------------------------- draft KV cache
@dataclass
class DraftKV:
    """Per-layer K/V keyed by position (the ring of the plan, without the ring).  K, V: [n, kv_heads, head_dim]."""
    cfg: Cfg
    pos: list = field(default_factory=list)  # one tensor of positions per layer is the same for all layers
    K: list = field(default_factory=list)
    V: list = field(default_factory=list)

    def __post_init__(self):
        self.d = [dict() for _ in range(self.cfg.layers)]  # layer -> {position: (k, v)}

    def put(self, layer, positions, k, v):
        for i, p in enumerate(positions.tolist()):
            self.d[layer][p] = (k[i].clone(), v[i].clone())

    def copy(self):
        o = DraftKV(self.cfg)
        o.d = [dict(x) for x in self.d]
        return o

    def gather(self, layer, lo, hi):
        """keys with lo < position <= hi, sorted by position: (positions, K, V)"""
        ps = sorted(p for p in self.d[layer] if lo < p <= hi)
        if not ps:
            e = torch.zeros(0, self.cfg.kv_heads, self.cfg.head_dim)
            return torch.zeros(0, dtype=torch.long), e, e
        return (torch.tensor(ps), torch.stack([self.d[layer][p][0] for p in ps]), torch.stack([self.d[layer][p][1] for p in ps]))


# --------------------------------------------------------------------------------------------------------- context step
def context_kv(cfg, w, taps, positions):
    """qwen3_dflash.py combine_hidden_states + precompute_and_store_context_kv.

    taps [n, n_taps*hidden] (the 5 tap rows concatenated in target_layer_ids order) -> fc -> hidden_norm ->
    per layer k_proj / v_proj -> per-head k_norm -> RoPE(k) at the row's position.  Returns (K, V) lists per layer
    of [n, kv_heads, head_dim].  The context rows never run through the layers."""
    n = taps.shape[0]
    ctx = F.linear(taps, w["fc.weight"])
    ctx = rms_norm(ctx, w["hidden_norm.weight"], cfg.eps)
    Ks, Vs = [], []
    for i in range(cfg.layers):
        p = f"layers.{i}.self_attn."
        k = F.linear(ctx, w[p + "k_proj.weight"]).view(n, cfg.kv_heads, cfg.head_dim)
        v = F.linear(ctx, w[p + "v_proj.weight"]).view(n, cfg.kv_heads, cfg.head_dim)
        k = rms_norm(k, w[p + "k_norm.weight"], cfg.eps)
        k = rope_neox(k, positions, cfg.rope_theta)
        Ks.append(k)
        Vs.append(v)
    return Ks, Vs


def context_step(cfg, w, kv: DraftKV, taps, positions):
    Ks, Vs = context_kv(cfg, w, taps, positions)
    for i in range(cfg.layers):
        kv.put(i, positions, Ks[i], Vs[i])


# --------------------------------------------------------------------------------------------------------- query pass
def attention(cfg, q, qpos, keys_pos, K, V):
    """Causal sliding-window GQA.  q [nq, heads, hd]; K, V [nk, kv_heads, hd] at keys_pos.
    Key j is visible to query i iff qpos[i] - window < keys_pos[j] <= qpos[i].  Scale head_dim**-0.5."""
    nq = q.shape[0]
    g = cfg.heads // cfg.kv_heads
    Kx = K.repeat_interleave(g, dim=1)  # head h uses kv head h // g
    Vx = V.repeat_interleave(g, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, Kx) * (cfg.head_dim ** -0.5)
    vis = (keys_pos[None, :] <= qpos[:, None]) & (keys_pos[None, :] > qpos[:, None] - cfg.window)
    scores = scores.masked_fill(~vis[None], float("-inf"))
    p = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.einsum("hqk,khd->qhd", p, Vx)


def query_pass(cfg, w, kv: DraftKV, embeds, positions, block_size=None):
    """qwen3_dflash.py DFlashQwen3Model.forward over DFlash2Qwen3DecoderLayer.forward (qwen3_dflash2.py).

    embeds [nq, hidden] (anchor row then MASK rows, scale 1.0), positions [nq].  Writes the query K/V into `kv`
    (a copy is NOT made; pass kv.copy() to keep the context-only cache).  Returns the final-normed hidden [nq, hidden].
    block_size = nq (the conv only looks one row back inside the block)."""
    nq = embeds.shape[0]
    block_size = block_size or nq
    h = embeds
    residual = None
    for i in range(cfg.layers):
        p = f"layers.{i}."
        # input_layernorm (fused add on all but the first layer)
        if residual is None:
            residual = h
            h = rms_norm(h, w[p + "input_layernorm.weight"], cfg.eps)
        else:
            residual = h + residual
            h = rms_norm(residual, w[p + "input_layernorm.weight"], cfg.eps)
        # attention conv prepare
        coef = F.linear(h, w[p + "attention_conv.kernel_projection.weight"]).reshape(nq, 2, cfg.conv_taps, cfg.hidden // cfg.conv_group)
        h_in = grouped_conv(h, coef[:, 0], w[p + "attention_conv.base_kernel"][0], block_size, cfg.conv_group)
        # attention
        a = p + "self_attn."
        q = F.linear(h_in, w[a + "q_proj.weight"]).view(nq, cfg.heads, cfg.head_dim)
        k = F.linear(h_in, w[a + "k_proj.weight"]).view(nq, cfg.kv_heads, cfg.head_dim)
        v = F.linear(h_in, w[a + "v_proj.weight"]).view(nq, cfg.kv_heads, cfg.head_dim)
        q = rms_norm(q, w[a + "q_norm.weight"], cfg.eps)
        k = rms_norm(k, w[a + "k_norm.weight"], cfg.eps)
        q = rope_neox(q, positions, cfg.rope_theta)
        k = rope_neox(k, positions, cfg.rope_theta)
        kv.put(i, positions, k, v)  # the query rows are written into the cache first, then read back
        lo = int(positions.min()) - cfg.window
        kp, K, V = kv.gather(i, lo, int(positions.max()))
        o = attention(cfg, q, positions, kp, K, V).reshape(nq, cfg.heads * cfg.head_dim)
        h = F.linear(o, w[a + "o_proj.weight"])
        # attention conv finish with the side-1 coefficients
        h = grouped_conv(h, coef[:, 1], w[p + "attention_conv.base_kernel"][1], block_size, cfg.conv_group)
        # post attention layernorm (fused add), mlp conv, mlp
        residual = h + residual
        h = rms_norm(residual, w[p + "post_attention_layernorm.weight"], cfg.eps)
        coef = F.linear(h, w[p + "mlp_conv.kernel_projection.weight"]).reshape(nq, 2, cfg.conv_taps, cfg.hidden // cfg.conv_group)
        h = grouped_conv(h, coef[:, 0], w[p + "mlp_conv.base_kernel"][0], block_size, cfg.conv_group)
        h = silu_mlp(h, w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"], w[p + "mlp.down_proj.weight"])
        h = grouped_conv(h, coef[:, 1], w[p + "mlp_conv.base_kernel"][1], block_size, cfg.conv_group)
    return rms_norm(h + residual, w["norm.weight"], cfg.eps)


# --------------------------------------------------------------------------------------------------------- head + selector
def top_k_candidates(cfg, lm_head, hidden_rows):
    """LogitsProcessor.get_top_k_tokens (output_multiplier 1.0, no softcap): head logits over min(target vocab, 248320)
    entries, top-k ids and their values (descending).  lm_head [V, hidden] is the MAIN model's head."""
    logits = F.linear(hidden_rows, lm_head[: cfg.vocab]).float()
    vals, ids = torch.topk(logits, cfg.sel_top_k, dim=-1)
    if cfg.output_multiplier != 1.0:
        vals = vals * cfg.output_multiplier
    return ids.to(torch.int64), vals.float()


def selector_hidden(w, hidden_rows):
    return F.linear(hidden_rows, w["candidate_selector.hidden_projection.weight"])


def score_edges(pred_tab, succ_tab, cand, unary, hid, anchor):
    """qwen3_dflash2.py _score_edges_reference semantics, for ONE request.  cand/unary [steps, K], hid [steps, rank],
    anchor int.  Returns S [steps, K(prev), K(cur)]:  S[s][a][b] = unary[s][b] + sum_r pred[prev_a][r] hid[s][r] succ[cand[s][b]][r]
    with prev_a = anchor for s = 0 (all rows equal) and cand[s-1][a] otherwise."""
    steps, K = cand.shape
    anchor = max(0, min(int(anchor), pred_tab.shape[0] - 1))
    prev = torch.empty_like(cand)
    prev[0] = anchor
    prev[1:] = cand[:-1]
    out = torch.empty(steps, K, K, dtype=torch.float32)
    for s in range(steps):
        P = pred_tab[prev[s]].float() * hid[s].float()[None, :]   # [K(prev), r]
        Sc = succ_tab[cand[s]].float()                            # [K(cur), r]
        out[s] = unary[s].float()[None, :] + P @ Sc.T
    return out


def selector_walk(scores, cand, temperature=0.0, gumbel=None):
    """_selector_walk_kernel: step 0 reads row 0 (all rows equal for the anchor), every next step reads the row of the
    candidate chosen at the previous step.  Greedy (temperature 0): plain argmax (lowest index on ties).  Sampled: argmax of
    scores/temperature + gumbel[s] (gumbel [steps, K], supplied by the caller: vLLM keys it by murmur3(seed ^ step<<32,
    pos + salt, token id), which is not reproduced here; our engine uses its own Philox stream, plan section 3.3).
    Returns (tokens [steps], chosen index [steps], q rows [steps, K] fp32 = the realised row, i.e. the draft
    distribution logits that the rejection step reads; softmax(q / T) is the draft distribution)."""
    steps, K = cand.shape
    toks, idxs, rows = [], [], []
    prev = 0
    for s in range(steps):
        row = scores[s, prev].float()
        z = row / temperature if temperature != 0.0 else row
        if temperature != 0.0:
            z = z + gumbel[s].float()
        i = int(torch.argmax(z))
        toks.append(int(cand[s, i]))
        idxs.append(i)
        rows.append(row)
        prev = i
    return torch.tensor(toks), torch.tensor(idxs), torch.stack(rows)


# --------------------------------------------------------------------------------------------------------- one draft round
def draft_block(cfg, w, kv: DraftKV, embed_rows, lm_head, last_pos, anchor_token, k, temperature=0.0, gumbel=None):
    """One DFlash2 draft round after the context step.  last_pos = position of the last committed row, anchor_token =
    the bonus token (query row 0), k = number of drafts (query rows = k + 1, fill-in layout).  embed_rows(ids) -> [n, hidden].
    Returns dict with tokens, cand, unary, scores, q_rows, hidden.  `kv` is not modified (a copy takes the query rows)."""
    nq = k + 1
    ids = torch.tensor([anchor_token] + [cfg.mask_token_id] * k)
    positions = last_pos + 1 + torch.arange(nq)
    emb = embed_rows(ids)  # input_embedding_scale 1.0
    kvq = kv.copy()
    hid = query_pass(cfg, w, kvq, emb, positions, block_size=nq)
    hs = hid[1:]  # rows 1..k are sampled; row 0 (the anchor) is not
    cand, unary = top_k_candidates(cfg, lm_head, hs)
    g = selector_hidden(w, hs)
    scores = score_edges(w["candidate_selector.predecessor_codebook"], w["candidate_selector.successor_codebook"], cand, unary, g, anchor_token)
    toks, idx, q = selector_walk(scores, cand, temperature, gumbel)
    return dict(tokens=toks, idx=idx, cand=cand, unary=unary, scores=scores, q_rows=q, hidden=hid)
