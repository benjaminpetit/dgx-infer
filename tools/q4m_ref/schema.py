"""Expected tensor schema of local-inference-lab/Qwen4-35B-A3B-NVFP4 (qwen4_moe), derived from config.json.

expected(cfg) -> {name: (safetensors dtype, shape tuple, group)}; the group names the byte-count bucket
(experts / other_main / mtp / ple / ple_proj are the buckets of docs/qwen4_plan.md Appendix A; vision is not listed).
"""
import json
import os
import struct

P = "model.language_model."

DT_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "U8": 1, "F8_E4M3": 1, "I32": 4, "F64": 8}


def load_cfg(model_dir):
    return json.load(open(os.path.join(model_dir, "config.json")))


def expected(cfg):
    t = cfg["text_config"]
    H = t["hidden_size"]
    L = t["num_hidden_layers"]
    S = t["hc_count"]
    LR = t["hc_lowrank"]
    E = t["num_experts"]
    I = t["moe_intermediate_size"]
    SI = t["shared_expert_intermediate_size"]
    nk, nv = t["linear_num_key_heads"], t["linear_num_value_heads"]
    dk, dv = t["linear_key_head_dim"], t["linear_value_head_dim"]
    qkv = nk * dk * 2 + nv * dv
    zdim = nv * dv
    nq, nkv, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    ih, ihd = t["indexer_n_heads"], t["indexer_head_dim"]
    assert t["ple_layer_ids"] == [2]  # config value is the 1-based position; the tensors live under layers.1
    out = {}

    def add(n, dt, shape, grp):
        assert n not in out, n
        out[n] = (dt, tuple(shape), grp)

    def mxfp8(n, N, K, grp="other_main"):
        add(n + ".weight", "F8_E4M3", (N, K), grp)
        add(n + ".weight_scale", "U8", (N, K // 32), grp)

    def hc(prefix, grp, inject=True):
        add(prefix + ".hc_norm.weight", "BF16", (S * H,), grp)
        add(prefix + ".input_mix_weight_down.weight", "BF16", (LR, S * H), grp)
        add(prefix + ".input_mix_weight_up.weight", "BF16", (S * H, LR), grp)
        if inject:
            add(prefix + ".block_inject_weight.weight", "BF16", (S, S * H), grp)

    add("lm_head.weight", "BF16", (t["vocab_size"], H), "other_main")
    add(P + "embed_tokens.weight", "BF16", (t["vocab_size"], H), "other_main")
    hc(P + "hyper_connection_mixer", "other_main", inject=False)
    for i in range(L):
        lp = f"{P}layers.{i}."
        hc(lp + "attn_hyper_connection", "other_main")
        hc(lp + "mlp_hyper_connection", "other_main")
        if t["layer_types"][i] == "linear_attention":
            a = lp + "linear_attn."
            add(a + "A_log", "BF16", (nv,), "other_main")
            add(a + "dt_bias", "BF16", (nv,), "other_main")
            add(a + "conv1d.weight", "BF16", (qkv, 1, t["linear_conv_kernel_dim"]), "other_main")
            add(a + "norm.weight", "BF16", (dv,), "other_main")
            add(a + "in_proj_a.weight", "BF16", (nv, H), "other_main")
            add(a + "in_proj_b.weight", "BF16", (nv, H), "other_main")
            mxfp8(a + "in_proj_qkv", qkv, H)
            mxfp8(a + "in_proj_z", zdim, H)
            mxfp8(a + "out_proj", H, zdim)
        else:
            a = lp + "self_attn."
            mxfp8(a + "q_proj", nq * hd * 2, H)
            mxfp8(a + "k_proj", nkv * hd, H)
            mxfp8(a + "v_proj", nkv * hd, H)
            mxfp8(a + "o_proj", H, nq * hd)
            add(a + "k_proj.k_scale", "F32", (), "other_main")
            add(a + "v_proj.v_scale", "F32", (), "other_main")
            add(a + "q_norm.weight", "BF16", (hd,), "other_main")
            add(a + "k_norm.weight", "BF16", (hd,), "other_main")
            add(a + "indexer.index_qk_proj.weight", "BF16", (ih * ihd + ihd, H), "other_main")
            add(a + "indexer.q_layernorm.weight", "BF16", (ihd,), "other_main")
            add(a + "indexer.k_layernorm.weight", "BF16", (ihd,), "other_main")
        m = lp + "mlp."
        add(m + "gate.weight", "BF16", (E, H), "other_main")
        add(m + "shared_expert.gate_proj.weight", "BF16", (SI, H), "other_main")
        add(m + "shared_expert.up_proj.weight", "BF16", (SI, H), "other_main")
        add(m + "shared_expert.down_proj.weight", "BF16", (H, SI), "other_main")
        add(m + "shared_expert_gate.weight", "BF16", (1, H), "other_main")
        for e in range(E):
            ep = f"{m}experts.{e}."
            for pj, (N, K) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                add(f"{ep}{pj}.weight", "U8", (N, K // 2), "experts")
                add(f"{ep}{pj}.weight_scale", "F8_E4M3", (N, K // 16), "experts")
                add(f"{ep}{pj}.weight_scale_2", "F32", (), "experts")
                add(f"{ep}{pj}.input_scale", "F32", (), "experts")
    # PLE (table + projections) under layer index 1
    pl = f"{P}layers.1.ple."
    nh = t["heads_per_ngram"] * 2  # bigram + trigram heads = 16
    pd = H // nh  # 128
    add(pl + "key_proj.weight", "BF16", (8192, H), "ple_proj")
    add(pl + "value_proj.weight", "BF16", (H, H), "ple_proj")
    add(pl + "conv1d.weight", "BF16", (8192, 1, t["ple_conv_kernel_size"]), "ple_proj")
    for n in ("norm_key", "norm_query", "norm_conv"):
        add(pl + n + ".weight", "BF16", (8192,), "ple_proj")
    add(pl + "ple_embedding.layer_multipliers", "I64", (3,), "ple_proj")
    add(pl + "ple_embedding.ngram_heads_offsets", "I64", (nh,), "ple_proj")
    add(pl + "ple_embedding.ngram_heads_vocab_sizes", "I64", (nh,), "ple_proj")
    add(pl + "ple_embedding.ngram_embedding.weight_scale", "BF16", (1,), "ple_proj")
    for s in range(t["split_ngram_parts"]):
        add(pl + f"ple_embedding.ngram_embedding.shard_{s}.weight", "F8_E4M3", (1250028, pd), "ple")
    # MTP, everything BF16, fused 3-D experts
    mp = "mtp."
    add(mp + "fc_embedding.weight", "BF16", (H, H), "mtp")
    add(mp + "fc_hidden.weight", "BF16", (H, H), "mtp")
    add(mp + "pre_fc_norm_embedding.weight", "BF16", (H,), "mtp")
    add(mp + "pre_fc_norm_hidden.weight", "BF16", (S * H,), "mtp")
    hc(mp + "hyper_connection_mixer", "mtp", inject=False)
    lp = mp + "layers.0."
    hc(lp + "attn_hyper_connection", "mtp")
    hc(lp + "mlp_hyper_connection", "mtp")
    a = lp + "self_attn."
    add(a + "q_proj.weight", "BF16", (nq * hd * 2, H), "mtp")
    add(a + "k_proj.weight", "BF16", (nkv * hd, H), "mtp")
    add(a + "v_proj.weight", "BF16", (nkv * hd, H), "mtp")
    add(a + "o_proj.weight", "BF16", (H, nq * hd), "mtp")
    add(a + "q_norm.weight", "BF16", (hd,), "mtp")
    add(a + "k_norm.weight", "BF16", (hd,), "mtp")
    add(a + "indexer.index_qk_proj.weight", "BF16", (ih * ihd + ihd, H), "mtp")
    add(a + "indexer.q_layernorm.weight", "BF16", (ihd,), "mtp")
    add(a + "indexer.k_layernorm.weight", "BF16", (ihd,), "mtp")
    m = lp + "mlp."
    add(m + "gate.weight", "BF16", (E, H), "mtp")
    add(m + "shared_expert.gate_proj.weight", "BF16", (SI, H), "mtp")
    add(m + "shared_expert.up_proj.weight", "BF16", (SI, H), "mtp")
    add(m + "shared_expert.down_proj.weight", "BF16", (H, SI), "mtp")
    add(m + "shared_expert_gate.weight", "BF16", (1, H), "mtp")
    add(m + "experts.gate_up_proj", "BF16", (E, 2 * I, H), "mtp")
    add(m + "experts.down_proj", "BF16", (E, H, I), "mtp")
    return out


def read_headers(model_dir):
    """-> ({name: (dtype, shape, file, abs_offset, nbytes)}, index_json)."""
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
    files = sorted(set(idx["weight_map"].values()))
    res = {}
    for f in files:
        with open(os.path.join(model_dir, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k == "__metadata__":
                continue
            s, e = v["data_offsets"]
            res[k] = (v["dtype"], tuple(v["shape"]), f, 8 + n + s, e - s)
    return res, idx
