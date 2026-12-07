#!/usr/bin/env python3
"""CPU checks for S1 (no GPU, no vLLM): the patch applies to the saved image files and compiles; tap helpers; the dump hook on stub
objects; s1_analyze (K1 stats and S1-a plumbing) on synthetic dumps produced by ref_dflash2 itself with a tiny random drafter.
  python3 test_s1_synth.py
"""
import glob
import importlib
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "vllm_patch"))
import torch  # noqa: E402

import apply_patch  # noqa: E402
import q4m_taps  # noqa: E402

TP = os.path.join(HERE, "..", "..", "third_party", "ref_qwen4", "vllm_image")
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, extra)


# 1. patch on a tree with the image layout
tmp = tempfile.mkdtemp()
SRC = {apply_patch.MODEL: "models_qwen4_exp/nvidia/model.py",
       apply_patch.DFLASH: "dflash2/v1/worker/gpu/spec_decode/dflash/speculator.py",
       apply_patch.DFLASH2: "dflash2/v1/worker/gpu/spec_decode/dflash2/speculator.py"}
for rel, src in SRC.items():
    os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
    shutil.copy(os.path.join(TP, src), os.path.join(tmp, rel))
    check("original sha " + rel, apply_patch.sha(os.path.join(tmp, rel)) == apply_patch.ORIG_SHA[rel])
check("patch applied to 3 files", len(apply_patch.apply(tmp)) == 3)
check("idempotent", apply_patch.apply(tmp) == [])
m = open(os.path.join(tmp, apply_patch.MODEL)).read()
check("model.py: mixin, setter, tap return", all(s in m for s in ["EagleModelMixin)", "def set_aux_hidden_state_layers", "return sample_hidden_states, q4m_aux", "q4m_tap_kind"]))
check("installed modules", all(os.path.exists(os.path.join(tmp, "q4m_dflash_patch", f)) for f in ["__init__.py", "taps.py", "dump.py"]))

# 2. taps
x = torch.randn(3, 4 * 8).bfloat16()
check("reduce_state mean", torch.allclose(q4m_taps.reduce_state(x, 4, "state_mean").float(), x.view(3, 4, 8).float().mean(1), atol=1e-2))
check("plan block_input", list(q4m_taps.plan((36, 20, 24, 28, 32), 40, "block_input")) == [20, 24, 28, 32, 36])
check("plan mlp -> id-1", list(q4m_taps.plan((36, 20), 40, "mlp_block_input")) == [19, 35])
try:
    q4m_taps.plan((40,), 40, "block_input")
    check("plan range error", False)
except ValueError:
    check("plan range error", True)

# 3. dump hook on stubs + tiny drafter + analysis
root = os.path.join(tmp, "root")
dd = os.path.join(root, "dumps", "tap_block_input_k3")
os.makedirs(dd)
os.environ["Q4M_DFLASH_DUMP_DIR"] = dd
import q4m_dump  # noqa: E402

importlib.reload(q4m_dump)
import ref_dflash2 as ref  # noqa: E402
import s1_analyze as an  # noqa: E402

torch.manual_seed(0)
cfg = ref.Cfg(hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, inter=96, window=64, vocab=500, n_taps=2, mask_token_id=7,
              conv_group=8, sel_rank=8, sel_top_k=16, target_layer_ids=(1, 2))
H, I, V = cfg.hidden, cfg.inter, cfg.vocab


def r(*s):
    return torch.randn(*s) * 0.05


w = {"fc.weight": r(H, 2 * H), "hidden_norm.weight": torch.ones(H) + r(H), "norm.weight": torch.ones(H) + r(H),
     "candidate_selector.hidden_projection.weight": r(8, H), "candidate_selector.predecessor_codebook": r(V, 8),
     "candidate_selector.successor_codebook": r(V, 8)}
for i in range(cfg.layers):
    p = f"layers.{i}."
    w[p + "self_attn.q_proj.weight"] = r(64, H)
    w[p + "self_attn.o_proj.weight"] = r(H, 64)
    w[p + "self_attn.k_proj.weight"] = r(32, H)
    w[p + "self_attn.v_proj.weight"] = r(32, H)
    w[p + "self_attn.q_norm.weight"] = torch.ones(16)
    w[p + "self_attn.k_norm.weight"] = torch.ones(16)
    for n in ["input_layernorm", "post_attention_layernorm"]:
        w[p + n + ".weight"] = torch.ones(H)
    w[p + "mlp.gate_proj.weight"] = r(I, H)
    w[p + "mlp.up_proj.weight"] = r(I, H)
    w[p + "mlp.down_proj.weight"] = r(H, I)
    for c in ["attention_conv", "mlp_conv"]:
        w[p + c + ".kernel_projection.weight"] = r(2 * 2 * (H // 8), H)
        w[p + c + ".base_kernel"] = r(2, 2, H)
embed = torch.randn(V, H).bfloat16()
head = torch.randn(V, H).bfloat16()
dr = an.Drafter(ref, cfg, w, embed, head)
ref.top_k_candidates = lambda c, hd, h: an.topk_chunked(ref, c, hd, h, chunk=128)
K = 3
NS = types.SimpleNamespace


def run_case(case):
    with open(os.path.join(dd, "CASE"), "w") as f:
        f.write(case + "\n")
    kv = ref.DraftKV(cfg)
    pos = 0
    spec = NS(num_query_per_req=K + 1, num_speculative_steps=K)
    for call in range(12):
        nsched, nsamp = (20, 1) if call == 0 else (1 + K, 1 + (call % 4))
        nrej = nsched - nsamp if call else 0
        nvalid = nsched - nrej
        taps = [torch.randn(nsched, H).bfloat16() for _ in range(2)]
        positions = torch.arange(pos, pos + nsched)
        spec.context_positions = torch.zeros(64, dtype=torch.long)
        spec.context_positions[:nsched] = positions
        ib = NS(num_reqs=1, query_start_loc_np=[0, nsched], idx_mapping_np=[0], is_prefilling_np=[call == 0], req_ids=["a"],
                input_ids=torch.arange(nsched))
        spec.input_buffers = NS(positions=torch.arange(K + 1), input_ids=torch.arange(K + 1))
        anchor = 11 + call
        q4m_dump.begin_round(spec, ib, taps, torch.tensor([nsamp]), torch.tensor([nrej]), torch.tensor([anchor]), torch.tensor([0]))
        cp = positions[:nvalid]
        tp = torch.cat([t[:nvalid] for t in taps], -1).float()
        ref.context_step(cfg, w, kv, tp, cp)
        o = ref.draft_block(cfg, w, kv, dr.embed_rows, head, int(cp[-1]), anchor, K)
        spec.draft_tokens = o["tokens"][None].clone()
        spec.candidate_sampler = NS(scores=o["q_rows"][None])
        q4m_dump.stash_candidates(spec, o["cand"][None], o["unary"][None], o["scores"][None], o["hidden"][1:][None])
        q4m_dump.end_round(spec, 1)
        pos = int(cp[-1]) + 1


run_case("strata128")
run_case("p0")
check("dump files written", len(os.listdir(os.path.join(dd, "strata128"))) == 12)
st = an.load_streams(dd)
rows = an.verified_rounds(next(iter(st["strata128"].values())))
exp = 1 + sum(c % 4 for c in range(1, 12)) / 11
check("verified rounds / tokens per round", len(rows) == 11 and abs(sum(x[2] for x in rows) / 11 - exp) < 1e-9)
out = []
v = an.report_k1(an.k1_table(root), out)
check("K1 report", v is not None and "Kill point K1" in "\n".join(out))
tot = an.s1a_config(dr, st, 50, log=lambda *a: None)
s = an.report_s1a(tot, [], "synthetic")
check("S1-a plumbing: identical -> overlap 1, agreement 1", s["overlap"] > 0.999 and s["agree"] > 0.999 and s["rr_median"] < 5e-3,
      f"overlap {s['overlap']:.4f} agree {s['agree']:.4f} rr {s['rr_median']:.1e}")
for f in glob.glob(os.path.join(dd, "strata128", "r*.pt")):
    rec = torch.load(f, weights_only=True)
    t = rec["reqs"][0]["taps"]
    rec["reqs"][0]["taps"] = t + (torch.randn_like(t.float()) * 3).bfloat16()
    torch.save(rec, f)
tot = an.s1a_config(dr, an.load_streams(dd, {"strata128"}), 50, log=lambda *a: None)
s = an.report_s1a(tot, [], "perturbed")
check("S1-a detects perturbed taps (negative control)", s["rr_median"] > 1e-2 or s["agree"] < 0.98, f"agree {s['agree']:.3f} rr {s['rr_median']:.2e}")
print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
