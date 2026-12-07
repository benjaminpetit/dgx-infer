"""Gate S0-a: the CPU port (ref_dflash2.py) against vLLM's own pure-torch code paths, fp32, random inputs.

vLLM itself cannot be imported on this machine, so the functions below are cut out of the saved vLLM sources
(third_party/ref_qwen4/vllm_image/dflash2/, from image vllm/vllm-openai:qwen4-arm64-cu132) with `ast`, their decorators and
class wrappers removed, and executed unmodified on CPU:
  qwen3_dflash2.py   _grouped_conv (CPU branch), _score_edges_reference
  rotary_embedding   RotaryEmbedding._compute_inv_freq / _compute_cos_sin_cache / forward_static, ApplyRotaryEmb.forward_static
  layernorm.py       RMSNormGated.forward_static (group_size None, no gate) = vLLM's native RMS norm
  logits_processor   LogitsProcessor.get_top_k_tokens (torch.topk path, stub lm_head)
Metric: err = max|port - vllm| / max|vllm| per tensor (scale-relative), gate err <= 1e-5 in fp32.

Usage: python3 test_s0a.py --ckpt DIR_WITH_config.json_and_model.safetensors [--out results.txt]
"""
import __future__
import argparse
import ast
import hashlib
import json
import os
import sys
import types

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_dflash2 as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
VLLM = os.path.join(HERE, "..", "..", "third_party", "ref_qwen4", "vllm_image", "dflash2")
GATE = 1e-5
LINES = []


def log(s):
    print(s, flush=True)
    LINES.append(s)


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def results(name, err, gate=GATE):
    ok = err <= gate
    log(f"  {'PASS' if ok else 'FAIL'}  {name:62s} max rel err {err:.3e}")
    return ok


# ------------------------------------------------------------------ pull vLLM functions out of the saved sources
def _tree(path):
    return ast.parse(open(os.path.join(VLLM, path)).read())


def _strip(node):
    node.decorator_list = []
    return node


def vllm_funcs(path, names, ns):
    """exec top-level FunctionDefs `names` of a vLLM source file, unchanged, into ns."""
    mod = ast.Module(body=[_strip(n) for n in _tree(path).body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
    exec(compile(mod, path, "exec", flags=__future__.annotations.compiler_flag), ns)


def vllm_methods(path, cls, names, ns, as_static=None):
    """exec methods `names` of class `cls` as plain functions (staticmethods unwrapped) into ns."""
    for c in _tree(path).body:
        if isinstance(c, ast.ClassDef) and c.name == cls:
            for n in c.body:
                if isinstance(n, ast.FunctionDef) and n.name in names:
                    mod = ast.Module(body=[_strip(n)], type_ignores=[])
                    exec(compile(mod, path, "exec", flags=__future__.annotations.compiler_flag), ns)
            return
    raise KeyError(cls)


def build_vllm():
    ns = dict(torch=torch, F=F)
    vllm_funcs("model_executor/models/qwen3_dflash2.py", {"_grouped_conv", "_score_edges_reference"}, ns)
    # rope
    rope = dict(torch=torch)
    vllm_methods("model_executor/layers/rotary_embedding/common.py", "ApplyRotaryEmb", {"forward_static"}, rope)
    ApplyRotaryEmb = types.SimpleNamespace(forward_static=rope["forward_static"])
    rope2 = dict(torch=torch, ApplyRotaryEmb=ApplyRotaryEmb)
    vllm_methods("model_executor/layers/rotary_embedding/base.py", "RotaryEmbeddingBase", {"_compute_inv_freq", "_compute_cos_sin_cache"}, rope2)
    vllm_methods("model_executor/layers/rotary_embedding/base.py", "RotaryEmbedding", {"forward_static"}, rope2)
    ns["rope"] = rope2
    # rms norm
    nrm = dict(torch=torch, F=F)
    vllm_methods("model_executor/layers/layernorm.py", "RMSNormGated", {"forward_static"}, nrm)
    ns["rms"] = nrm["forward_static"]
    # top-k
    lp = dict(torch=torch, F=F)
    vllm_funcs("model_executor/layers/logits_processor.py", {"_topk"}, lp)
    lp["_flashinfer_topk"] = lambda: None
    vllm_methods("model_executor/layers/logits_processor.py", "LogitsProcessor", {"_apply_head", "_mask_outside_vocab", "get_top_k_tokens"}, lp)
    ns["lp"] = lp
    return ns


# ------------------------------------------------------------------ tests
def test_conv(V, w, cfg):
    log("[conv] _grouped_conv CPU branch")
    g = torch.Generator().manual_seed(1)
    ok = True
    worst = 0.0
    # random tensors plus the real base_kernel of every layer / side
    for block, rows in [(2, 2), (4, 4), (8, 8), (8, 16), (4, 11), (8, 5), (3, 9), (1, 4), (8, 1), (8, 40)]:
        base = torch.randn(cfg.conv_taps, cfg.hidden, generator=g)
        x = torch.randn(rows, cfg.hidden, generator=g)
        delta = 0.3 * torch.randn(rows, cfg.conv_taps, cfg.hidden // cfg.conv_group, generator=g)
        ref = V["_grouped_conv"](x, delta, base, block, cfg.hidden // cfg.conv_group, cfg.conv_group, cfg.conv_taps)
        got = R.grouped_conv(x, delta, base, block, cfg.conv_group)
        e = rel(got, ref)
        worst = max(worst, e)
    ok &= results("random x/delta/base, 10 (block, rows) combos", worst)
    worst = 0.0
    for i in range(cfg.layers):
        for kind in ("attention_conv", "mlp_conv"):
            bk = w[f"layers.{i}.{kind}.base_kernel"]
            for side in (0, 1):
                h = torch.randn(8, cfg.hidden, generator=g)
                coef = F.linear(h, w[f"layers.{i}.{kind}.kernel_projection.weight"]).reshape(8, 2, cfg.conv_taps, cfg.hidden // cfg.conv_group)
                x = torch.randn(8, cfg.hidden, generator=g)
                ref = V["_grouped_conv"](x, coef[:, side], bk[side], 8, cfg.hidden // cfg.conv_group, cfg.conv_group, cfg.conv_taps)
                got = R.grouped_conv(x, coef[:, side], bk[side], 8, cfg.conv_group)
                worst = max(worst, rel(got, ref))
    ok &= results("real base_kernel + kernel_projection, 5 layers x 2 convs x 2 sides", worst)
    return ok


def test_edges(V, w, cfg):
    log("[selector] _score_edges_reference")
    g = torch.Generator().manual_seed(2)
    ok = True
    pred, succ = w["candidate_selector.predecessor_codebook"], w["candidate_selector.successor_codebook"]
    Wp = w["candidate_selector.hidden_projection.weight"]
    worst = 0.0
    for steps in (1, 3, 7):
        b = 3
        cand = torch.stack([torch.stack([torch.randperm(cfg.vocab, generator=g)[: cfg.sel_top_k] for _ in range(steps)]) for _ in range(b)])
        unary = 5 * torch.randn(b, steps, cfg.sel_top_k, generator=g)
        hs = torch.randn(b, steps, cfg.hidden, generator=g)
        hid = F.linear(hs, Wp)
        anchor = torch.tensor([5, 248077, 17])
        ref = V["_score_edges_reference"](pred, succ, cand, unary, hid, anchor, cfg.sel_top_k)
        for r in range(b):
            got = R.score_edges(pred, succ, cand[r], unary[r], hid[r], anchor[r])
            worst = max(worst, rel(got, ref[r]))
    ok &= results("real codebooks + hidden_projection, steps 1/3/7, 3 requests", worst)
    # out-of-range anchor is clamped
    cand = torch.randint(0, cfg.vocab, (1, 2, cfg.sel_top_k), generator=g)
    unary = torch.randn(1, 2, cfg.sel_top_k, generator=g)
    hid = torch.randn(1, 2, cfg.sel_rank, generator=g)
    a = torch.tensor([cfg.vocab + 50])
    ref = V["_score_edges_reference"](pred, succ, cand, unary, hid, a, cfg.sel_top_k)
    ok &= results("anchor id past the vocabulary (clamped)", rel(R.score_edges(pred, succ, cand[0], unary[0], hid[0], a[0]), ref[0]))
    return ok


def test_rope(V, cfg):
    log("[rope] RotaryEmbedding.forward_static, NeoX, theta 1e7, rotary_dim = head_dim")
    ns = V["rope"]

    class Fake:
        pass

    f = Fake()
    f.rotary_dim = cfg.head_dim
    f.base = cfg.rope_theta
    f.max_position_embeddings = 70000
    f._compute_inv_freq = lambda base: ns["_compute_inv_freq"](f, base)
    cache = ns["_compute_cos_sin_cache"](f)
    g = torch.Generator().manual_seed(3)
    worst = 0.0
    for n in (1, 4, 8, 300):
        pos = torch.randint(0, 66000, (n,), generator=g)
        x = torch.randn(n, cfg.heads, cfg.head_dim, generator=g)
        ref, _ = ns["forward_static"](pos, x.clone(), None, cfg.head_dim, cfg.head_dim, cache, True)
        worst = max(worst, rel(R.rope_neox(x, pos, cfg.rope_theta), ref))
    return results("positions up to 66000, 1/4/8/300 rows", worst)


def test_norm(V, w, cfg):
    log("[rmsnorm] RMSNormGated.forward_static (native vLLM RMS norm)")
    g = torch.Generator().manual_seed(4)
    x = torch.randn(9, cfg.hidden, generator=g) * 3
    ok = True
    for name in ("norm.weight", "hidden_norm.weight", "layers.2.input_layernorm.weight", "layers.4.post_attention_layernorm.weight"):
        ref = V["rms"](x, None, w[name], cfg.eps, torch.float32)
        ok &= results(f"{name}", rel(R.rms_norm(x, w[name], cfg.eps), ref))
    xh = torch.randn(9, 16, cfg.head_dim, generator=g)
    ref = V["rms"](xh, None, w["layers.0.self_attn.q_norm.weight"], cfg.eps, torch.float32)
    ok &= results("layers.0.self_attn.q_norm.weight (per head)", rel(R.rms_norm(xh, w["layers.0.self_attn.q_norm.weight"], cfg.eps), ref))
    return ok


def test_topk(V, cfg):
    log("[head] LogitsProcessor.get_top_k_tokens, stub lm_head, vocab 20000")
    lp = V["lp"]
    g = torch.Generator().manual_seed(5)
    vocab = 20000
    W = torch.randn(vocab, cfg.hidden, generator=g) * 0.05
    h = torch.randn(7, cfg.hidden, generator=g)

    class Head:
        weight = W
        tp_size = 1
        quant_method = types.SimpleNamespace(apply=lambda head, x, bias=None: F.linear(x, head.weight))
        shard_indices = types.SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=0)

    self_ = types.SimpleNamespace(scale=1.0, soft_cap=None, head_dtype=None, org_vocab_size=vocab)
    self_._apply_head = lambda lm, hs, b: lp["_apply_head"](self_, lm, hs, b)
    self_._mask_outside_vocab = lambda lg, lm: lp["_mask_outside_vocab"](self_, lg, lm)
    ids_ref, val_ref = lp["get_top_k_tokens"](self_, Head, h, cfg.sel_top_k)
    ids, val = R.top_k_candidates(types.SimpleNamespace(vocab=vocab, sel_top_k=cfg.sel_top_k, output_multiplier=1.0), W, h)
    ok = bool((ids == ids_ref).all())
    log(f"  {'PASS' if ok else 'FAIL'}  candidate ids identical (7 rows x 16)")
    return results("unary logits", rel(val, val_ref)) and ok


def test_attention(cfg):
    log("[attention] sliding-window causal GQA vs torch SDPA with an explicit mask (independent torch code, not vLLM)")
    g = torch.Generator().manual_seed(6)
    ok = True
    worst = 0.0
    for nk, nq, window in [(300, 4, 2048), (5000, 8, 2048), (3000, 4, 256)]:
        c = R.Cfg(window=window)
        kpos = torch.arange(1000, 1000 + nk)
        qpos = kpos[-nq:] + 1 - 0  # queries follow the cache; a few overlap
        qpos = torch.arange(1000 + nk - 2, 1000 + nk - 2 + nq)  # two rows overwrite cached positions as in a re-draft
        K = torch.randn(nk, 2, 128, generator=g)
        V = torch.randn(nk, 2, 128, generator=g)
        q = torch.randn(nq, 16, 128, generator=g)
        # keys visible to queries must include the query rows themselves: extend the cache to cover qpos
        extra = int(qpos.max()) - int(kpos.max())
        if extra > 0:
            kpos = torch.cat([kpos, torch.arange(int(kpos.max()) + 1, int(kpos.max()) + 1 + extra)])
            K = torch.cat([K, torch.randn(extra, 2, 128, generator=g)])
            V = torch.cat([V, torch.randn(extra, 2, 128, generator=g)])
        got = R.attention(c, q, qpos, kpos, K, V)
        vis = (kpos[None, :] <= qpos[:, None]) & (kpos[None, :] > qpos[:, None] - window)
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], K.repeat_interleave(8, 1).transpose(0, 1)[None], V.repeat_interleave(8, 1).transpose(0, 1)[None], attn_mask=vis[None, None])
        worst = max(worst, rel(got, o[0].transpose(0, 1)))
    ok &= results("nk 300/5000/3000, windows 2048/2048/256", worst)
    return ok


def test_walk(cfg):
    log("[walk] selector walk vs a literal transcription of _selector_walk_kernel (greedy), and sampled with supplied noise")
    g = torch.Generator().manual_seed(7)
    steps, K = 7, 16
    scores = torch.randn(steps, K, K, generator=g)
    cand = torch.stack([torch.randperm(1000, generator=g)[:K] for _ in range(steps)])
    toks, idx, q = R.selector_walk(scores, cand)
    prev = 0
    exp_t, exp_i = [], []
    for s in range(steps):
        row = scores[s, prev]
        i = int(row.argmax())
        exp_t.append(int(cand[s, i]))
        exp_i.append(i)
        prev = i
    ok = exp_t == toks.tolist() and exp_i == idx.tolist()
    ok &= all(torch.equal(q[s], scores[s, exp_i[s - 1] if s else 0]) for s in range(steps))
    log(f"  {'PASS' if ok else 'FAIL'}  greedy tokens, indices and realised rows identical (7 steps)")
    gum = -torch.log(-torch.log(torch.rand(steps, K, generator=g).clamp(1e-9, 1 - 1e-9)))
    toks2, idx2, _ = R.selector_walk(scores, cand, temperature=0.7, gumbel=gum)
    prev = 0
    okk = True
    for s in range(steps):
        i = int((scores[s, prev] / 0.7 + gum[s]).argmax())
        okk &= i == int(idx2[s])
        prev = i
    log(f"  {'PASS' if okk else 'FAIL'}  sampled walk (Gumbel-max at T=0.7 with supplied noise)")
    return ok and okk


def test_structure(cfg, w):
    log("[forward] structural invariants of the full drafter on the real checkpoint (fp32, random taps / embeddings)")
    g = torch.Generator().manual_seed(8)
    ok = True
    kv = R.DraftKV(cfg)
    n_ctx, base_pos = 24, 5000
    taps = torch.randn(n_ctx, cfg.n_taps * cfg.hidden, generator=g)
    pos = torch.arange(base_pos, base_pos + n_ctx)
    R.context_step(cfg, w, kv, taps, pos)
    last = int(pos[-1])
    emb = torch.randn(8, cfg.hidden, generator=g)
    qpos = last + 1 + torch.arange(8)
    h8 = R.query_pass(cfg, w, kv.copy(), emb, qpos, block_size=8)
    # 1. causality inside the block + conv looks back one row only: a 4-row block equals the first 4 rows of the 8-row block
    h4 = R.query_pass(cfg, w, kv.copy(), emb[:4], qpos[:4], block_size=4)
    e = rel(h4, h8[:4])
    ok &= results("k=3 block (4 rows) == first 4 rows of the k=7 block (8 rows)", e, 1e-5)
    # 2. changing a later row does not change earlier rows
    emb2 = emb.clone()
    emb2[6:] += 1.0
    h8b = R.query_pass(cfg, w, kv.copy(), emb2, qpos, block_size=8)
    ok &= results("perturbing rows 6..7 leaves rows 0..5 unchanged", rel(h8b[:6], h8[:6]), 1e-6)
    ok &= bool((h8b[6:] - h8[6:]).abs().max() > 1e-3)
    # 3. window: context older than 2048 positions is invisible
    kv2 = R.DraftKV(cfg)
    far = torch.arange(0, 100)
    R.context_step(cfg, w, kv2, torch.randn(100, cfg.n_taps * cfg.hidden, generator=g), far)
    R.context_step(cfg, w, kv2, taps, pos)
    ha = R.query_pass(cfg, w, kv2.copy(), emb, qpos, block_size=8)
    ok &= results("rows at positions 0..99 (> 2048 back) do not change the output", rel(ha, h8), 1e-6)
    # 4. the draft KV is only the context rows plus the query rows; the context step does not depend on the query pass
    ok &= all(len(kv.d[i]) == n_ctx for i in range(cfg.layers))
    log(f"  {'PASS' if ok else 'FAIL'}  context step wrote {n_ctx} rows per layer; query pass on a copy leaves it unchanged")
    # 5. stale cache rows at positions >= first query position are overwritten by the query rows (rejected-row contract)
    kv3 = kv.copy()
    junk = torch.randn(3, cfg.n_taps * cfg.hidden, generator=g)
    R.context_step(cfg, w, kv3, junk, torch.tensor([last + 1, last + 2, last + 3]))
    hc = R.query_pass(cfg, w, kv3.copy(), emb, qpos, block_size=8)
    ok &= results("stale context rows at the query positions are overwritten (rejected-row contract)", rel(hc, h8), 1e-6)
    return bool(ok)


def test_controls_and_round(V, w, cfg):
    log("[controls] the comparisons are not vacuous (a wrong port must fail), and one full draft round runs")
    g = torch.Generator().manual_seed(9)
    ok = True
    x = torch.randn(16, cfg.hidden, generator=g)
    delta = 0.3 * torch.randn(16, cfg.conv_taps, cfg.hidden // cfg.conv_group, generator=g)
    base = torch.randn(cfg.conv_taps, cfg.hidden, generator=g)
    ref = V["_grouped_conv"](x, delta, base, 8, cfg.hidden // cfg.conv_group, cfg.conv_group, cfg.conv_taps)
    bad = R.grouped_conv(x, delta, base, 4, cfg.conv_group)  # wrong block size
    e = rel(bad, ref)
    ok &= e > 1e-2
    log(f"  {'PASS' if e > 1e-2 else 'FAIL'}  conv with the wrong block size is detected (err {e:.2e})")
    bad = R.grouped_conv(x, delta.flip(1), base, 8, cfg.conv_group)  # taps swapped
    e = rel(bad, ref)
    ok &= e > 1e-2
    log(f"  {'PASS' if e > 1e-2 else 'FAIL'}  conv with swapped taps is detected (err {e:.2e})")
    # one complete draft round (context step, query pass, head, selector, walk) with a small random lm_head / embedding table
    small = R.Cfg(vocab=8000, mask_token_id=7999)
    lm = torch.randn(8000, cfg.hidden, generator=g) * 0.05
    emb = torch.randn(8000, cfg.hidden, generator=g) * 0.02
    wl = dict(w)
    wl["candidate_selector.predecessor_codebook"] = w["candidate_selector.predecessor_codebook"][:8000]
    wl["candidate_selector.successor_codebook"] = w["candidate_selector.successor_codebook"][:8000]
    kv = R.DraftKV(small)
    R.context_step(small, wl, kv, torch.randn(10, small.n_taps * small.hidden, generator=g), torch.arange(300, 310))
    out = R.draft_block(small, wl, kv, lambda ids: emb[ids], lm, 309, anchor_token=123, k=3)
    okr = out["tokens"].shape == (3,) and all(int(out["tokens"][s]) in out["cand"][s].tolist() for s in range(3)) and bool(torch.isfinite(out["scores"]).all())
    okr &= out["scores"].shape == (3, 16, 16) and out["hidden"].shape == (4, 2048)
    log(f"  {'PASS' if okr else 'FAIL'}  full draft round k=3: tokens {out['tokens'].tolist()} from the candidate lists, scores finite, shapes ok")
    return bool(ok and okr)


def facts(ckpt, w_raw_cfg):
    log("[checkpoint facts]")
    path = os.path.join(ckpt, "model.safetensors")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    log(f"  size {os.path.getsize(path)} B  sha256 {h.hexdigest()}")
    from safetensors import safe_open
    tot, n, dts = 0, 0, set()
    with safe_open(path, "pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_slice(k)
            n += 1
            dts.add(t.get_dtype())
            sh = t.get_shape()
            b = 2 * (sh[0] * (sh[1] if len(sh) > 1 else 1) * (sh[2] if len(sh) > 2 else 1))
            tot += b
    log(f"  {n} tensors, dtypes {sorted(dts)}, tensor bytes {tot}")
    return h.hexdigest() == "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d" and n == 81 and dts == {"BF16"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    cfg, w = R.load(a.ckpt, torch.float32)
    V = build_vllm()
    log(f"S0-a: torch {torch.__version__}, fp32, gate max rel err <= {GATE:g}")
    allok = facts(a.ckpt, None)
    log(f"  {'PASS' if allok else 'FAIL'}  checkpoint matches the plan's sha256 / 81 tensors / all BF16")
    for fn, args in [(test_conv, (V, w, cfg)), (test_edges, (V, w, cfg)), (test_rope, (V, cfg)), (test_norm, (V, w, cfg)),
                     (test_topk, (V, cfg)), (test_attention, (cfg,)), (test_walk, (cfg,)), (test_structure, (cfg, w)), (test_controls_and_round, (V, w, cfg))]:
        allok &= bool(fn(*args))
    log("S0-a RESULT: " + ("PASS" if allok else "FAIL"))
    if a.out:
        open(a.out, "w").write("\n".join(LINES) + "\n")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
