#!/usr/bin/env python3
"""Q0: run the Qwen4 vLLM image (vllm/vllm-openai:qwen4-arm64-cu132) on local-inference-lab/Qwen4-35B-A3B-NVFP4 (qwen4_moe)
and dump golden per-layer activations for diffing the q4m engine / tools/q4m_ref. Copy of tools/ref_dump/dump_goldens.py
adapted to the new image (shared expert deferred into the HC combine, 40 layers, H 2048, 256 experts / top-8).

Runs INSIDE the vllm image (see run.sh).
Everything is captured by forward hooks / method wrappers installed on the live
model in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0), nothing in vLLM is patched.

Output layout:  <out>/manifest.json
                <out>/<prompt>/tokens.json          ids, greedy output, top-20 per step
                <out>/<prompt>/c<call>/<tensor>.npy raw tensors (bf16 stored as uint16)
call 0 = prefill, calls 1 and 2 = the first two decode forwards (T = 1).
See README.md for the tensor catalogue.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, OrderedDict

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

KEEP_LAST = 64  # rows kept per tensor for long-prompt prefill
N_CALLS = 3  # prefill + 2 decode forwards
# Bulky debug-only tensors: for prefills longer than AUX_FULL_MAX tokens only the last KEEP_LAST rows are
# kept even in "full" mode (keeps total size < 6 GB). The core per-layer set is always kept in full.
AUX_FULL_MAX = 128
AUX_KINDS = {
    "gdn.in_proj_qkvz", "gdn.conv_out", "gdn.q_l2", "gdn.k_l2", "gdn.v", "gdn.core_out_prenorm", "gdn.out_proj_in",
    "attn.qkv_proj", "attn.q", "attn.gate", "attn.o_proj_in", "attn.indexer_topk", "moe.shared_out",
    "ple.kv_proj", "ple.ngram_embedding",
}
XN_LAYERS = {0, 1, 39}  # layers for which the 4H grouped-RMSNorm output is stored
MAX_NEW = 64
LOGPROBS = 20

# --------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------
P1_TEXT = (
    "Write a Python function `merge_intervals(intervals)` that takes a list of "
    "[start, end] pairs, merges all overlapping intervals and returns the merged "
    "list sorted by start. Include a short docstring, handle the empty list, and "
    "add three assert-based tests."
)
P2_TEXT = (
    "Traduisez et résumez ce paragraphe en une seule phrase, puis expliquez en "
    "chinois les mots difficiles.\n\n"
    "La ville de Lyon, située au confluent du Rhône et de la Saône, est connue "
    "pour sa gastronomie, ses traboules et sa Fête des Lumières, qui attire "
    "chaque année des millions de visiteurs venus admirer les illuminations "
    "des façades et des places. Autrefois capitale des Gaules, elle fut aussi "
    "un centre majeur de l'industrie de la soie, dont l'héritage se retrouve "
    "dans les quartiers de la Croix-Rousse.\n\n"
    "里昂位于罗讷河与索恩河的交汇处，以美食、秘密通道（traboules）和每年十二月举行的灯光节而闻名。"
    "这座城市曾是高卢的首都，也是欧洲丝绸工业的重要中心，至今仍保留着丝绸工人居住的古老街区。"
    "每年灯光节期间，数以百万计的游客涌入城市，欣赏被灯光点亮的建筑和广场。"
    "Les habitants disent souvent que Lyon est la capitale mondiale de la gastronomie, "
    "et les bouchons lyonnais, petits restaurants traditionnels, servent des "
    "spécialités comme la quenelle, le tablier de sapeur et la cervelle de canut."
)
_SENTENCES = [
    "The harbor town woke slowly each morning, as fog rolled off the water and the first boats pushed out past the breakwater.",
    "A careful gardener learns that patience matters more than strength, because roots grow on their own schedule and cannot be hurried.",
    "In the archive, the clerks catalogued letters by date, then by sender, then by the faint smell of the paper they were written on.",
    "Engineers building the long bridge argued for years about cables, until a winter storm settled the question more decisively than any report.",
    "The old railway line, abandoned for decades, now carries walkers who pause at each station to read the weathered timetables.",
    "When the orchestra tuned before the concert, the hall filled with a restless hum that somehow promised order.",
    "She kept a notebook of unfinished sentences, convinced that one day two of them would turn out to belong together.",
    "Merchants along the river traded salt, cloth, and rumors, and of the three it was rumors that traveled fastest.",
    "The lighthouse keeper recorded the weather twice a day, and the logbooks became a quiet history of storms nobody else remembered.",
    "A good map omits almost everything, and the skill lies in knowing which few things the traveler will actually need.",
    "Beneath the market square lay cellars older than the town charter, used in turn for wine, for grain, and for hiding.",
    "The students compared two proofs of the same theorem, one short and clever, the other long and illuminating, and preferred neither.",
    "Winter in the mountain village meant shuttered windows, thick soup, and stories told slightly differently each time.",
    "The translator spent a week on a single line of poetry, trying to carry the music across without dropping the meaning.",
    "Beekeepers say a hive has a mood, and that it can be read from the pitch of the humming at dusk.",
    "The museum's smallest room held a single clock, and visitors invariably lingered there longer than in the great galleries.",
    "Fishermen mended nets on the quay, trading advice about tides that younger sailors pretended not to need.",
    "A compiler, like a patient editor, reads everything twice and complains only about what truly cannot be understood.",
    "The desert road stretched on for hours, and the only landmarks were the occasional fence post and the slow turning of the sky.",
    "In spring the canal banks filled with students, bicycles, and the earnest chatter of people who had just finished exams.",
    "The baker rose before dawn so that the whole street would wake to the smell of bread, and never mentioned it.",
    "Historians disagree about the cause of the famine, but they agree that the records were kept most carefully after it ended.",
    "A single lamp in a window can make a whole valley feel inhabited, which is why the villagers took turns lighting it.",
    "The chess club met in the back of the library, where the only rule was that every game must be replayed afterwards.",
    "Cartographers of the old school drew sea monsters where their knowledge ran out, a modest form of honesty.",
    "The new bridge opened without ceremony, and by evening the ferry captains were already telling stories about the old crossing.",
    "She learned to read the weather from the way the swallows flew, and the radio forecasts only confirmed it.",
    "Every town has a hill from which the whole place makes sense, and children are always the first to find it.",
    "The physicist insisted that a good experiment is one whose failure would teach you something, and designed accordingly.",
    "At the end of the season the vineyard workers shared a long table, and the wine, as always, tasted better than it was.",
]


def prose(n_words: int) -> str:
    paras, words, k = [], 0, 0
    while words < n_words:
        sents = [_SENTENCES[(k * 7 + j * 3) % len(_SENTENCES)] for j in range(6)]
        para = f"Paragraph {k + 1}. " + " ".join(sents)
        paras.append(para)
        words += len(para.split())
        k += 1
    return "\n\n".join(paras)


def _chat_ids(tok, user_text: str, enable_thinking: bool | None) -> list[int]:
    kw = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    ids = tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=True,
        add_generation_prompt=True,
        **kw,
    )
    return list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)


def _fit_prose(tok, prefix: str, target: int) -> str:
    """Longest word-prefix of the deterministic prose whose chat prompt has <= target tokens."""
    words = prose(target).split(" ")
    lo, hi = 1, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(_chat_ids(tok, prefix + " ".join(words[:mid]), None)) <= target:
            lo = mid
        else:
            hi = mid - 1
    return prefix + " ".join(words[:lo])


def build_prompts(tok) -> "OrderedDict[str, dict]":
    """name -> {ids, mode ('full' | 'last64'), user_text, enable_thinking}"""
    P = OrderedDict()

    def add(name, text, mode, think=None, target=None):
        P[name] = dict(
            user_text=text, mode=mode, enable_thinking=think, ids=_chat_ids(tok, text, think)
        )

    add("p0", "Hello", "full")
    add("p1", P1_TEXT, "full")
    add("p2", P2_TEXT, "full")
    add("p3", _fit_prose(tok, "Summarize the following text in two sentences.\n\n", 1500), "last64")
    add("p4", _fit_prose(tok, "Summarize the following text in two sentences.\n\n", 4500), "last64")
    # p5: <|endoftext|> in the middle of the prompt (PLE n-gram segments reset at EOS): two chat prompts glued with raw EOS ids
    eos = 248044
    P["p5"] = dict(user_text="[EOS-in-middle] Hello / merge_intervals", mode="full", enable_thinking=None,
                   ids=_chat_ids(tok, "Hello", None) + [eos] + _chat_ids(tok, "Name three primary colours.", None)[:-0 or None])
    return P


# --------------------------------------------------------------------------
# capture machinery
# --------------------------------------------------------------------------
def _to_np(t: torch.Tensor):
    t = t.detach().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).cpu().numpy().view(np.uint16), "bfloat16"
    if t.dtype == torch.float8_e4m3fn:
        return t.view(torch.uint8).cpu().numpy(), "float8_e4m3fn"
    a = t.cpu().numpy()
    return a, str(a.dtype)


class Capture:
    def __init__(self):
        self.on = False
        self.call = -1
        self.T = 0
        self.mode = "full"
        self.dir = None
        self.entries = {}  # tensor name -> manifest dict
        self.meta = {}  # per-forward info
        self.fired = Counter()  # "c<call>:<kind>" -> number of tensors recorded
        self.stash = {}
        self.in_forward = False
        self.desc = {}

    # -- lifecycle ---------------------------------------------------------
    def begin(self, out_dir: str, mode: str):
        self.dir, self.mode = out_dir, mode
        self.entries, self.meta, self.stash = {}, {}, {}
        self.call = -1
        self.on = True
        self.fired = Counter()
        os.makedirs(out_dir, exist_ok=True)

    def end(self):
        self.on = False

    @property
    def active(self):
        return self.on and 0 <= self.call < N_CALLS and self.in_forward

    # -- recording ---------------------------------------------------------
    def rec(self, kind: str, t, layer: int | None = None, rows=True, full=False, desc="", module=""):
        if not self.active or t is None:
            return
        if isinstance(t, (tuple, list)):
            t = t[0]
        if not isinstance(t, torch.Tensor):
            return
        positions = None
        if rows:
            keep_all = full or self.call > 0 or (self.mode == "full" and not (kind in AUX_KINDS and self.T > AUX_FULL_MAX))
            start = 0 if keep_all else max(0, self.T - KEEP_LAST)
            t = t[start:]
            positions = [start, self.T]
        arr, dt = _to_np(t)
        name = f"L{layer:02d}.{kind}" if layer is not None else kind
        sub = os.path.join(self.dir, f"c{self.call}")
        os.makedirs(sub, exist_ok=True)
        fn = os.path.join(sub, name + ".npy")
        np.save(fn, arr)
        self.entries[f"c{self.call}/{name}"] = dict(
            file=os.path.relpath(fn, self.dir),
            shape=list(arr.shape),
            dtype=dt,
            stored_as=str(arr.dtype),
            positions_kept=positions,  # [first_row, num_tokens_in_forward) or null if not per-token
            description=desc,
            module=module,
            bytes=int(arr.nbytes),
        )
        self.fired[f"c{self.call}:{kind}"] += 1


CAP = Capture()
FORCE = dict(dir=None, prompt=None)


def _first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def install_hooks(model) -> dict:
    """Install all hooks on the loaded model; returns info about what was found."""
    lm = model.language_model if hasattr(model, "language_model") else model
    core = lm.model
    cap = CAP
    info = {"layers": len(core.layers), "has_ple_layers": [], "gdn_layers": [], "attn_layers": []}
    qsa_topk = {}

    # ---- model forward: call counter + token metadata -------------------
    def core_pre(mod, args, kwargs):
        cap.in_forward = True
        if not cap.on:
            return
        cap.call += 1
        pos = kwargs.get("positions", args[1] if len(args) > 1 else None)
        ids = kwargs.get("input_ids", args[0] if args else None)
        emb = kwargs.get("inputs_embeds")
        cap.T = int(pos.shape[-1])
        if cap.call >= N_CALLS:
            return
        cap.meta[f"c{cap.call}"] = dict(
            T=cap.T,
            positions_shape=list(pos.shape),
            positions_first_row=pos.reshape(-1, pos.shape[-1])[0, :4].tolist(),
            positions_last=int(pos.reshape(-1, pos.shape[-1])[0, -1]),
            input_ids_given=ids is not None,
            inputs_embeds_given=emb is not None,
            kwargs=sorted(kwargs.keys()),
            input_ids_tail=(ids.reshape(-1)[-8:].tolist() if ids is not None else None),
        )
        if emb is not None:
            cap.rec("embed", emb, full=True, desc="inputs_embeds passed into Qwen4ExpModel.forward (embed_tokens output, bf16 [T,H])",
                    module="language_model.model.embed_tokens")
        if cap.call < N_CALLS:
            cap.stash["gdn_states_layers"] = []

    def core_post(mod, args, kwargs, out):
        if cap.on and 0 <= cap.call < N_CALLS and cap.call == 0:
            try:
                _snapshot_states(core, cap)
            except Exception as e:  # best effort
                cap.meta["state_snapshot_error"] = repr(e)
        cap.in_forward = False

    core.register_forward_pre_hook(core_pre, with_kwargs=True)
    core.register_forward_hook(core_post, with_kwargs=True)

    # ---- embedding --------------------------------------------------------
    def emb_hook(mod, args, out):
        if cap.active:
            cap.rec("embed", out, full=True,
                    desc="embed_tokens output, bf16 [T,H]; NOT yet repeated 4x into the HC state",
                    module="language_model.model.embed_tokens")

    core.embed_tokens.register_forward_hook(emb_hook)

    # ---- HC wrappers -----------------------------------------------------
    def wrap_hc(hc, layer, role, keep_xn):
        pre = f"{role}_hc"
        orig = dict(mix=hc.mix, cam=getattr(hc, "combine_and_mix", None), dai=hc._down_and_inject)
        path = f"language_model.model.layers.{layer}.{role}_hyper_connection" if layer is not None else "language_model.model.hyper_connection_mixer"
        st = {}

        def dai(xn):
            lowrank, inj = orig["dai"](xn)
            st["xn"], st["lowrank"] = xn, lowrank
            return lowrank, inj

        def emit(out, how):
            state, block_in, inj = out
            L = layer
            if how == "final":
                cap.rec("final.state", state, desc="post-layer-47 materialized 4H state (= final mixer's combined state; HC outer, H inner)", module=path + ".combine_and_mix[0]")
                cap.rec("final.mixer_out", block_in, full=True, desc="final hyper_connection_mixer output [T,H] = lm_head input (the 'sample_hidden_states')", module=path + ".combine_and_mix[1]")
                cap.rec("final.lowrank", st.get("lowrank"), desc="final mixer silu(down(xn)/4) low-rank [T,320]", module=path + "._down_and_inject")
                cap.rec("final.xn", st.get("xn"), desc="final mixer grouped GemmaRMSNorm output [T,4H]", module=path)
                return
            if role == "attn":
                cap.rec("attn_hc.state_in", state, L, desc="materialized 4H state entering attn-HC (after previous layer's delayed combine; after PLE for layer 1)", module=path)
                cap.rec("attn_hc.block_input", block_in, L, desc="attn-HC block_input [T,H] = input to GDN/QSA", module=path)
                cap.rec("attn_hc.inj_logits", inj, L, desc="attn-HC injection logits [T,4] (raw linear output; weight=2*sigmoid(x/4)); consumed by the MLP-HC combine", module=path)
                cap.rec("attn_hc.lowrank", st.get("lowrank"), L, desc="silu(down(xn)/4) [T,320]", module=path + "._down_and_inject")
                if L in XN_LAYERS:
                    cap.rec("attn_hc.xn", st.get("xn"), L, desc="grouped GemmaRMSNorm(state) [T,4H]", module=path)
            else:
                cap.rec("mlp_hc.state_in", state, L, desc="materialized 4H state entering mlp-HC = state_in + attn_out*2sigmoid(attn_inj/4)", module=path)
                cap.rec("mlp_hc.block_input", block_in, L, desc="mlp-HC block_input [T,H] = input to the MoE block", module=path)
                cap.rec("mlp_hc.inj_logits", inj, L, desc="mlp-HC injection logits [T,4]; consumed by the next layer's attn-HC combine", module=path)
                cap.rec("mlp_hc.lowrank", st.get("lowrank"), L, desc="silu(down(xn)/4) [T,320]", module=path + "._down_and_inject")
                if L in XN_LAYERS:
                    cap.rec("mlp_hc.xn", st.get("xn"), L, desc="grouped GemmaRMSNorm(state) [T,4H]", module=path)

        def mix(h):
            out = orig["mix"](h)
            if cap.active:
                emit(out, "final" if layer is None else "mix")
            return out

        def cam(h, blk, inj):
            out = orig["cam"](h, blk, inj)
            if cap.active:
                emit(out, "final" if layer is None else "cam")
            return out

        hc._down_and_inject = dai
        hc.mix = mix
        if orig["cam"] is not None:
            hc.combine_and_mix = cam

    # ---- per layer --------------------------------------------------------
    for i, layer in enumerate(core.layers):
        wrap_hc(layer.attn_hyper_connection, i, "attn", True)
        wrap_hc(layer.mlp_hyper_connection, i, "mlp", True)
        pfx = f"language_model.model.layers.{i}"

        def layer_hook(mod, args, kwargs, out, i=i, pfx=pfx):
            if not cap.active:
                return
            hs, mlp_out, inj = out
            # materialize the delayed combine exactly like vLLM would (model.py final / next layer)
            post = mod.mlp_hyper_connection.combine(hs, mlp_out, inj)
            cap.rec("post_state", post, i, desc="materialized 4H state after the layer = x_mid + moe_out*2sigmoid(mlp_inj/4) (computed with vLLM's own hc_combine kernel)", module=pfx + ".mlp_hyper_connection.combine")

        layer.register_forward_hook(layer_hook, with_kwargs=True)

        # MoE block. In this image the shared expert is deferred into the HC combine (GatedSharedMoEOutput): the block
        # returns routed [T,H], shared (ungated) [T,H] and the gate logit [T,1]; the HC combine adds routed + sigmoid(g)*shared
        # in fp32 and applies the injection before the single bf16 rounding of the state.
        def moe_hook(mod, args, out, i=i, pfx=pfx):
            if hasattr(out, "routed"):
                cap.rec("moe.routed", out.routed, i, desc="routed-experts output [T,H] (bf16) before the deferred shared-expert add", module=pfx + ".mlp(routed)")
                cap.rec("moe.shared_raw", out.shared, i, desc="UNGATED shared expert output [T,H] (BF16 weights)", module=pfx + ".mlp(shared)")
                o = (out.routed.float() + torch.sigmoid(out.shared_gate.float()) * out.shared.float()).to(torch.bfloat16)
                cap.rec("moe.out", o, i, desc="routed + sigmoid(gate)*shared, fp32 sum rounded once to bf16 (vLLM keeps it in fp32 inside hc_combine; this is a reconstruction)", module=pfx + ".mlp")
            else:
                cap.rec("moe.out", out, i, desc="MoE block output [T,H]", module=pfx + ".mlp")

        layer.mlp.register_forward_hook(moe_hook)

        if FORCE["dir"]:
            def force_pre(mod, args, kwargs, i=i):
                if not (cap.active and cap.call == 0):
                    return None
                fn = os.path.join(FORCE["dir"], FORCE["prompt"], "c0", f"L{i:02d}.mlp_hc.block_input.npy")
                if not os.path.exists(fn):
                    return None
                a = torch.from_numpy(np.load(fn).astype(np.int32)).to(torch.int32)
                g = (a << 16).view(torch.float32).to(torch.bfloat16).to(next(mod.parameters()).device if False else "cuda")
                hs = args[0] if args else kwargs["hidden_states"]
                if g.shape != hs.shape:
                    return None
                if args:
                    return (g,) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = g
                return args, kwargs

            layer.mlp.register_forward_pre_hook(force_pre, with_kwargs=True)

        def gate_hook(mod, args, out, i=i, pfx=pfx):
            cap.rec("router_logits", out, i, desc="mlp.gate output [T,256] (router logits before softmax/top-k); dtype as produced by GateLinear", module=pfx + ".mlp.gate")

        layer.mlp.gate.register_forward_hook(gate_hook)

        layer.mlp.shared_expert_gate.register_forward_hook(
            lambda m, a, o, i=i, pfx=pfx: cap.rec("moe.shared_gate_logit", o, i, desc="shared_expert_gate logit [T,1]", module=pfx + ".mlp.shared_expert_gate"))

        # router: capture vLLM's actual top-k selection
        router = getattr(layer.mlp.experts, "router", None)
        if router is not None and hasattr(router, "select_experts"):
            orig_sel = router.select_experts

            def sel(hidden_states, router_logits, *a, _o=orig_sel, i=i, pfx=pfx, **k):
                r = _o(hidden_states, router_logits, *a, **k)
                if cap.active:
                    w, ids = r[0], r[1]
                    cap.rec("router_topk_weights", w, i, desc="vLLM's actual router top-k weights [T,10] (softmax->topk->renorm), dtype as produced", module=pfx + ".mlp.experts.router.select_experts")
                    cap.rec("router_topk_ids", ids, i, desc="vLLM's actual selected expert ids [T,10] (order as produced by the topk kernel)", module=pfx + ".mlp.experts.router.select_experts")
                return r

            router.select_experts = sel

        if layer.layer_type == "linear_attention":
            info["gdn_layers"].append(i)
            ga = layer.linear_attn
            ga.register_forward_hook(lambda m, a, kw, o, i=i, pfx=pfx: cap.rec("attn.out", o, i, desc="GDN module output [T,H] (after out_proj)", module=pfx + ".linear_attn"), with_kwargs=True)
            ga.in_proj_qkvz.register_forward_hook(lambda m, a, o, i=i, pfx=pfx: cap.rec("gdn.in_proj_qkvz", o, i, desc="GDN in_proj_qkvz output [T,16384] = [q 2048 | k 2048 | v 6144 | z 6144]; flat layout (16 k-heads x128, 48 v-heads x128)", module=pfx + ".linear_attn.in_proj_qkvz"))
            ga.in_proj_ba.register_forward_hook(lambda m, a, o, i=i, pfx=pfx: cap.rec("gdn.in_proj_ba", o, i, desc="GDN in_proj_ba output [T,96] = [b 48 | a 48]", module=pfx + ".linear_attn.in_proj_ba"))
            ga.register_forward_pre_hook(lambda m, a, i=i: cap.stash.__setitem__("gdn_layer", i))
            if getattr(ga, "_fused_gdn_gated_rms_norm", None) is not None:
                fn_orig = ga._fused_gdn_gated_rms_norm

                def fused_norm(*a, _o=fn_orig, i=i, pfx=pfx, **k):
                    x = k.get("x")
                    if cap.active and x is not None:
                        cap.rec("gdn.core_out_prenorm", x.view(x.shape[0], -1), i, desc="GDN core attention output BEFORE the gated RMSNorm [T,6144] (48 v-heads x128)", module=pfx + ".linear_attn._fused_gdn_gated_rms_norm(x)")
                    return _o(*a, **k)

                ga._fused_gdn_gated_rms_norm = fused_norm
            else:
                ga.norm.register_forward_pre_hook(lambda m, a, i=i, pfx=pfx: cap.rec("gdn.core_out_prenorm", a[0].reshape(a[0].shape[0], -1), i, desc="GDN core attention output BEFORE the gated RMSNorm [T,6144]", module=pfx + ".linear_attn.norm"))
            ga.out_proj.register_forward_pre_hook(lambda m, a, i=i, pfx=pfx: cap.rec("gdn.out_proj_in", a[0], i, desc="GDN out_proj input [T,6144]: gated-RMSNorm(core_attn_out, z), heads flattened", module=pfx + ".linear_attn.out_proj"))
        else:
            info["attn_layers"].append(i)
            sa = layer.self_attn
            sa.register_forward_hook(lambda m, a, kw, o, i=i, pfx=pfx: cap.rec("attn.out", o, i, desc="QSA attention module output [T,H] (after o_proj)", module=pfx + ".self_attn"), with_kwargs=True)
            sa.qkv_proj.register_forward_hook(lambda m, a, o, i=i, pfx=pfx: cap.rec("attn.qkv_proj", o, i, desc="merged qkv(+indexer qk) projection output [T, 12288(q,gate per head interleaved)+512+512 + 640 indexer]", module=pfx + ".self_attn.qkv_proj"))
            sa.o_proj.register_forward_pre_hook(lambda m, a, i=i, pfx=pfx: cap.rec("attn.o_proj_in", a[0], i, desc="o_proj input [T,6144] = attention output * sigmoid(gate), heads flattened", module=pfx + ".self_attn.o_proj"))
            # indexer selection
            idx = sa.indexer
            idx_orig = idx.forward

            def idx_fwd(*a, _o=idx_orig, i=i, pfx=pfx, **k):
                r = _o(*a, **k)
                if cap.active:
                    cap.rec("attn.indexer_topk", r[0], i, desc="QSA indexer packed selection [T,2052+1]: request-relative token indices, -1 padded, last column = valid count", module=pfx + ".self_attn.indexer")
                return r

            idx.forward = idx_fwd
            # q / gate / k / v seen by the sparse attention kernel
            impl = sa.impl
            impl_orig = impl.forward

            def impl_fwd(layer_mod, query, kv_cache, attn_metadata, output, *a, _o=impl_orig, i=i, pfx=pfx, sa=sa, **k):
                if cap.active:
                    n = attn_metadata.num_actual_tokens
                    cap.rec("attn.q", query[:n], i, desc="query after q_norm(Gemma)+partial-rope(64 of 256, mrope interleaved) [T,24,256]", module=pfx + ".self_attn.impl.forward(query)")
                    og = k.get("output_gate")
                    cap.rec("attn.gate", og[:n] if og is not None else None, i, desc="output gate fed to sparse-attn kernel (pre-sigmoid) [T,24,256]", module=pfx + ".self_attn.impl.forward(output_gate)")
                    try:
                        bs = kv_cache.shape[2]  # [nblk, kvh, bs, 2*hd] BLNHC
                        cap.meta.setdefault("attn_kv_cache_layout", dict(shape=list(kv_cache.shape), dtype=str(kv_cache.dtype), strides=list(kv_cache.stride()), note="transpose(1,2) then split(head_dim,-1) -> key/value caches [nblk, bs, kv_heads, head_dim]"))
                        cap.meta.setdefault("attn_block_table_row0", attn_metadata.block_table[0, :4].tolist())
                        hd = sa.head_dim
                        slots = attn_metadata.slot_mapping[:n].long()
                        blk, off = slots // bs, slots % bs
                        kc, vc = kv_cache.transpose(1, 2).split(hd, dim=-1)
                        cap.rec("attn.k", kc[blk, off], i, desc="K as stored in the paged cache (post k_norm + rope) [T,2,256]", module=pfx + ".self_attn.kv_cache")
                        cap.rec("attn.v", vc[blk, off], i, desc="V as stored in the paged cache [T,2,256]", module=pfx + ".self_attn.kv_cache")
                    except Exception as e:
                        cap.meta.setdefault("kv_read_error", repr(e))
                return _o(layer_mod, query, kv_cache, attn_metadata, output, *a, **k)

            impl.forward = impl_fwd

        # PLE
        if getattr(layer, "ple", None) is not None:
            info["has_ple_layers"].append(i)
            ple = layer.ple
            def ple_hook(m, a, kw, o, i=i, pfx=pfx):
                hs = a[0] if a else kw.get("hidden_states")
                cap.rec("ple.in", hs, i, desc="PLE input: materialized 4H state (= layer-0 post_state)", module=pfx + ".ple")
                cap.rec("ple.out", o, i, desc="PLE output 4H state fed to attn_hyper_connection of this layer", module=pfx + ".ple")

            ple.register_forward_hook(ple_hook, with_kwargs=True)
            ple.ple_embedding.register_forward_hook(lambda m, a, o, i=i, pfx=pfx: cap.rec("ple.ngram_embedding", o, i, desc="n-gram embedding output (before _dequantize_embeddings)", module=pfx + ".ple.ple_embedding"))
            ple.kv_proj.register_forward_hook(lambda m, a, o, i=i, pfx=pfx: cap.rec("ple.kv_proj", o, i, desc="PLE merged key|value projection output [T,10240+2560]", module=pfx + ".ple.kv_proj"))

    # ---- GDN internals: module-level helpers used by _forward_core ----------
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as G

    if hasattr(G, "fused_post_conv_prep"):
        fpcp = G.fused_post_conv_prep

        def fpcp_w(*a, **k):
            r = fpcp(*a, **k)
            if cap.active:
                i = cap.stash.get("gdn_layer")
                co = k.get("conv_output")
                cap.rec("gdn.conv_out", co, i, desc="post causal-conv1d + SiLU mixed [q|k|v] [T,10240] (prefill; input of fused_post_conv_prep)", module="qwen_gdn_linear_attn.fused_post_conv_prep(conv_output)")
                names = ["gdn.q_l2", "gdn.k_l2", "gdn.v", "gdn.g", "gdn.beta"]
                descs = ["q after L2 norm [1,T,16,128]", "k after L2 norm [1,T,16,128]", "v [1,T,48,128]", "g = -exp(A_log)*softplus(a+dt_bias) fp32 [1,T,48] (exp'd if flashinfer backend)", "beta = sigmoid(b) [1,T,48]"]
                for n, dsc, t in zip(names, descs, r):
                    cap.rec(n, t.squeeze(0), i, desc=dsc + " (prefill only)", module="qwen_gdn_linear_attn.fused_post_conv_prep")
            return r

        G.fused_post_conv_prep = fpcp_w
    if hasattr(G, "causal_conv1d_update"):
        ccu = G.causal_conv1d_update

        def ccu_w(*a, **k):
            r = ccu(*a, **k)
            if cap.active:
                cap.rec("gdn.conv_out", r, cap.stash.get("gdn_layer"), desc="post causal-conv1d-update + SiLU mixed [q|k|v] [T,10240] (decode)", module="qwen_gdn_linear_attn.causal_conv1d_update")
            return r

        G.causal_conv1d_update = ccu_w

    # ---- final mixer ------------------------------------------------------
    wrap_hc(core.hyper_connection_mixer, None, "final", False)

    # ---- logits -----------------------------------------------------------
    def lp_pre(mod, args):
        if cap.on and 0 <= cap.call < N_CALLS:
            h = args[1] if len(args) > 1 else None
            cap.stash["logits_in"] = h

    def lp_post(mod, args, out):
        if cap.on and 0 <= cap.call < N_CALLS and out is not None:
            cap.in_forward = True  # logits are computed after the model forward returned
            try:
                cap.rec("logits.hidden", cap.stash.get("logits_in"), rows=False, desc="hidden states fed to lm_head (rows = sampled positions, i.e. last token) [1,H]", module="language_model.logits_processor(args[1])")
                cap.rec("logits", out, rows=False, desc="full logits row(s) from LogitsProcessor [1,248320] (raw, pre-temperature)", module="language_model.logits_processor")
            finally:
                cap.in_forward = False

    lm.logits_processor.register_forward_pre_hook(lp_pre)
    lm.logits_processor.register_forward_hook(lp_post)
    return info


def _snapshot_states(core, cap: Capture):
    """Best effort: GDN conv/ssm states and PLE conv state after prefill, for p0-p2."""
    if cap.mode != "full":
        return
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    if not isinstance(md, dict):
        return
    for i, layer in enumerate(core.layers):
        if layer.layer_type != "linear_attention":
            continue
        ga = layer.linear_attn
        m = md.get(ga.prefix)
        if m is None:
            continue
        idx = getattr(m, "non_spec_state_indices_tensor", None)
        if idx is None:
            continue
        slot = int(idx.reshape(-1)[0])
        kv = ga.kv_cache
        kv = kv[0] if isinstance(kv, (list, tuple)) and len(kv) and isinstance(kv[0], (list, tuple)) else kv
        conv, ssm = kv[0], kv[1]
        cap.meta.setdefault("gdn_state_layout", dict(conv_cache=dict(shape=list(conv.shape), dtype=str(conv.dtype), strides=list(conv.stride())), ssm_cache=dict(shape=list(ssm.shape), dtype=str(ssm.dtype), strides=list(ssm.stride())), slot_used=slot))
        cap.in_forward = True
        try:
            cap.rec("gdn.conv_state_after", conv[slot], i, rows=False, desc=f"GDN conv state after prefill, cache slot {slot}, shape as stored in vLLM mamba cache", module=ga.prefix + ".kv_cache[0]")
            cap.rec("gdn.ssm_state_after", ssm[slot], i, rows=False, desc=f"GDN recurrent state after prefill, cache slot {slot}, shape as stored in vLLM mamba cache", module=ga.prefix + ".kv_cache[1]")
        finally:
            cap.in_forward = False


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def build_llm(max_model_len=16384, moe_backend="cutlass", kv="bfloat16", indexer_kv=None):
    from vllm import LLM

    extra = {}
    if indexer_kv:
        extra["attention_config"] = {"indexer_kv_dtype": indexer_kv}
    return LLM(
        model="/model",
        quantization="modelopt_mixed",
        trust_remote_code=True,
        max_model_len=max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=max_model_len,  # whole prompt prefills in ONE forward
        enable_prefix_caching=False,
        kv_cache_dtype=kv,  # "auto" = bf16 KV; "fp8" = the card's setting (per-layer k/v scales from the checkpoint)
        enforce_eager=True,
        gpu_memory_utilization=0.55,
        kv_cache_memory_bytes=3 * 1024**3,
        limit_mm_per_prompt={"image": 0, "video": 0},
        moe_backend=moe_backend,
        enable_flashinfer_autotune=False,
        # PLE table: image default (cpu_offload, pinned host memory). no speculative_config: plain greedy decode
        **extra,
    )


def run_prompt(llm, name, spec, out_root):
    from vllm import SamplingParams

    pdir = os.path.join(out_root, name)
    FORCE["prompt"] = name
    CAP.begin(pdir, spec["mode"])
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW, min_tokens=MAX_NEW, ignore_eos=True, logprobs=LOGPROBS, seed=0)
    t0 = time.time()
    out = llm.generate([{"prompt_token_ids": spec["ids"]}], sp, use_tqdm=False)[0]
    CAP.end()
    comp = out.outputs[0]
    steps = []
    for tid, lp in zip(comp.token_ids, comp.logprobs):
        ranked = sorted(lp.items(), key=lambda kv: (kv[1].rank if kv[1].rank is not None else 10**9))
        steps.append([[int(k), float(v.logprob)] for k, v in ranked[:LOGPROBS]])
    tok = llm.get_tokenizer()
    eos_ids = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")} - {None}
    first_eos = next((j for j, t in enumerate(comp.token_ids) if t in eos_ids), None)
    toks = dict(
        name=name,
        user_text=spec["user_text"],
        enable_thinking=spec["enable_thinking"],
        prompt_text=tok.decode(spec["ids"]),
        input_ids=spec["ids"],
        output_ids=list(comp.token_ids),
        output_text=comp.text,
        first_eos_index=first_eos,
        top20_per_step=steps,
        sampling=dict(temperature=0, max_tokens=MAX_NEW, ignore_eos=True, logprobs=LOGPROBS),
    )
    with open(os.path.join(pdir, "tokens.json"), "w") as f:
        json.dump(toks, f)
    calls = CAP.meta
    exp_T = {0: len(spec["ids"]), 1: 1, 2: 1}
    for c, T in exp_T.items():
        got = calls.get(f"c{c}", {}).get("T")
        if got != T:
            print(f"WARNING {name}: forward c{c} had T={got}, expected {T}", flush=True)
    entry = dict(
        mode=spec["mode"],
        n_input_tokens=len(spec["ids"]),
        n_output_tokens=len(comp.token_ids),
        enable_thinking=spec["enable_thinking"],
        tokens_file=f"{name}/tokens.json",
        forwards=calls,
        tensors=dict(CAP.entries),
        hooks_fired=dict(sorted(CAP.fired.items())),
        seconds=round(time.time() - t0, 1),
    )
    print(f"{name}: T={len(spec['ids'])} tensors={len(CAP.entries)} MB={sum(e['bytes'] for e in CAP.entries.values())/1e6:.0f} {entry['seconds']}s", flush=True)
    print("  output:", repr(comp.text[:200]), flush=True)
    return entry


# --------------------------------------------------------------------------
# Phase 6a: MTP drafter oracle (--mtp). Class-level wrappers record every drafter forward during generation with
# speculative_config {"method": "mtp", "num_speculative_tokens": 1}; call 0 is the drafter's prefill pass over the
# whole prompt (rows 0..T-1), calls 1/2 the first decode-time passes. Saved as <out>/<prompt>/mtp.<name>.npy
# (call 0) and mtp.c<k>.<name>.npy (k >= 1). Never touches goldens/latest.
# --------------------------------------------------------------------------
MTP = dict(on=False, call=-1, dir=None, max_calls=3, hooked=False)


def _mtp_save(name, t, call=None):
    call = MTP["call"] if call is None else call
    if t is None or call >= MTP["max_calls"]:
        return
    if isinstance(t, (tuple, list)):
        t = t[0]
    if not isinstance(t, torch.Tensor):
        return
    arr, _ = _to_np(t)
    pre = "mtp." if call == 0 else f"mtp.c{call}."
    np.save(os.path.join(MTP["dir"], pre + name + ".npy"), arr)


def install_mtp_class_hooks():
    from vllm.models.qwen4_exp.nvidia import mtp as M

    P = M.Qwen4ExpMultiTokenPredictor
    O = M.Qwen4ExpMTP
    orig_p = P.forward
    orig_o = O.forward

    def hook_instance(self):
        if MTP["hooked"]:
            return
        MTP["hooked"] = True
        on = lambda: MTP["on"] and MTP["call"] >= 0
        self.fc_embedding.register_forward_hook(lambda m, a, o: on() and _mtp_save("fc_embedding", o))
        self.fc_hidden.register_forward_hook(lambda m, a, o: on() and _mtp_save("fc_hidden", o))
        self.pre_fc_norm_hidden.register_forward_hook(lambda m, a, o: on() and _mtp_save("pre_fc_norm_hidden", o))
        self.pre_fc_norm_embedding.register_forward_hook(lambda m, a, o: on() and _mtp_save("pre_fc_norm_embedding", o))
        layer = self.layers[0]
        for role, hc in (("attn", layer.attn_hyper_connection), ("mlp", layer.mlp_hyper_connection)):
            orig_cam = hc.combine_and_mix

            def cam(h, blk, inj, _o=orig_cam, role=role):
                out = _o(h, blk, inj)
                if on():
                    _mtp_save(f"{role}_hc.state_in", out[0])
                    _mtp_save(f"{role}_hc.block_input", out[1])
                    _mtp_save(f"{role}_hc.inj_logits", out[2])
                return out

            hc.combine_and_mix = cam
        layer.self_attn.register_forward_hook(lambda m, a, kw, o: on() and _mtp_save("attn.out", o), with_kwargs=True)
        layer.self_attn.qkv_proj.register_forward_hook(lambda m, a, o: on() and _mtp_save("attn.qkv_proj", o))
        layer.self_attn.o_proj.register_forward_pre_hook(lambda m, a: on() and _mtp_save("attn.o_proj_in", a[0]))
        layer.mlp.register_forward_hook(lambda m, a, o: on() and _mtp_save("moe.out", o))
        layer.mlp.gate.register_forward_hook(lambda m, a, o: on() and _mtp_save("router_logits", o))

        def layer_hook(m, a, kw, out):
            if on():
                hs, mlp_out, inj = out
                _mtp_save("post_state", layer.mlp_hyper_connection.combine(hs, mlp_out, inj))

        layer.register_forward_hook(layer_hook, with_kwargs=True)

    def fwd_p(self, input_ids, positions, hidden_states=None, intermediate_tensors=None, inputs_embeds=None, spec_step_idx=0):
        if MTP["on"]:
            hook_instance(self)
            MTP["call"] += 1
            if MTP["call"] < MTP["max_calls"]:
                _mtp_save("input_ids", input_ids)
                _mtp_save("positions", positions)
                _mtp_save("hidden_in", hidden_states)
        out = orig_p(self, input_ids, positions, hidden_states, intermediate_tensors, inputs_embeds, spec_step_idx)
        if MTP["on"] and MTP["call"] < MTP["max_calls"] and isinstance(out, tuple):
            _mtp_save("sample_hidden", out[0])
            _mtp_save("multi_hidden", out[1])
        return out

    def fwd_o(self, *a, **k):
        out = orig_o(self, *a, **k)
        if MTP["on"] and MTP["call"] == 0 and isinstance(out, tuple):
            with torch.no_grad():
                lg = self.compute_logits(out[0])
            _mtp_save("logits", lg.float())
        return out

    P.forward = fwd_p
    O.forward = fwd_o


def _spec_counters(llm):
    out = {}
    try:
        for m in llm.get_metrics():
            if "spec_decode" in m.name:
                v = getattr(m, "value", None) if hasattr(m, "value") else sum(getattr(m, "values", []))
                out[m.name] = out.get(m.name, 0) + v
    except Exception as e:  # noqa
        out["error"] = repr(e)
    return out


def mtp_main(a):
    from vllm import LLM, SamplingParams

    install_mtp_class_hooks()
    llm = LLM(
        model="/model", quantization="modelopt_mixed", trust_remote_code=True, max_model_len=16384, max_num_seqs=1,
        max_num_batched_tokens=16384, enable_prefix_caching=False, kv_cache_dtype="bfloat16", enforce_eager=True,
        gpu_memory_utilization=0.55, kv_cache_memory_bytes=3 * 1024**3, limit_mm_per_prompt={"image": 0, "video": 0},
        moe_backend=a.moe_backend, enable_flashinfer_autotune=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    )
    tok = llm.get_tokenizer()
    prompts = build_prompts(tok)
    want = "p0,p1,p2,p3,p4,p5" if a.prompts == "all" else a.prompts
    prompts = OrderedDict((k, v) for k, v in prompts.items() if k in want.split(","))
    for name, spec in prompts.items():
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        MTP.update(on=True, call=-1, dir=d)
        before = _spec_counters(llm)
        sp = SamplingParams(temperature=0.0, max_tokens=64, min_tokens=64, ignore_eos=True, seed=0)
        out = llm.generate([{"prompt_token_ids": spec["ids"]}], sp, use_tqdm=False)[0]
        MTP["on"] = False
        after = _spec_counters(llm)
        delta = {k: (after.get(k, 0) - before.get(k, 0)) if isinstance(v, (int, float)) else v for k, v in after.items()}
        json.dump(dict(input_ids=spec["ids"], output_ids=list(out.outputs[0].token_ids), n_mtp_calls=MTP["call"] + 1, spec_metrics=delta),
                  open(os.path.join(d, "mtp.tokens.json"), "w"))
        print(f"{name}: T={len(spec['ids'])} drafter calls={MTP['call'] + 1} spec={delta} out={out.outputs[0].text[:60]!r}", flush=True)
    print("DONE", a.out, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mtp", action="store_true", help="6a: dump the MTP drafter oracle instead of the main-model goldens")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="all")
    ap.add_argument("--force-mlp", default=None, help="golden run dir whose c0 mlp_hc.block_input replaces the MoE block input (backend-band measurement)")
    ap.add_argument("--kv", default="bfloat16", help="KV cache dtype: bfloat16 or fp8 (checkpoint k/v scales). NOTE: \"auto\" resolves to fp8 for this checkpoint (kv_cache_scheme)")
    ap.add_argument("--indexer-kv", default=None, help="indexer_kv_dtype: bf16 (default) or fp8")
    ap.add_argument("--long-dir", default=None, help="Q4: dir with <name>/tokens.json long prompts (make_long_q4m.py); names in --prompts that are not built in are read from it (last64 mode)")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument(
        "--moe-backend",
        default="cutlass",
        help="vLLM NVFP4 MoE backend. Default 'cutlass' (VLLM_CUTLASS) is bit-reproducible run to run; "
        "'auto' (= flashinfer_cutlass, what the production launcher uses) and 'marlin' are not.",
    )
    a = ap.parse_args(argv)
    if a.mtp:
        return mtp_main(a)
    import vllm

    FORCE['dir'] = a.force_mlp
    llm = build_llm(max_model_len=a.max_model_len, moe_backend=a.moe_backend, kv=a.kv, indexer_kv=a.indexer_kv)
    tok = llm.get_tokenizer()
    prompts = build_prompts(tok)
    if a.long_dir:
        for nm in a.prompts.split(","):
            pth = os.path.join(a.long_dir, nm, "tokens.json")
            if nm not in prompts and os.path.exists(pth):
                prompts[nm] = dict(user_text=f"[long prompt {nm}]", mode="last64", enable_thinking=False, ids=json.load(open(pth))["input_ids"])
    if a.prompts != "all":
        prompts = OrderedDict((k, v) for k, v in prompts.items() if k in a.prompts.split(","))
    info = llm.apply_model(install_hooks)[0]
    os.makedirs(a.out, exist_ok=True)
    manifest = dict(
        run_id=os.path.basename(a.out.rstrip("/")),
        created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        vllm_version=vllm.__version__,
        torch_version=torch.__version__,
        engine=dict(kv_cache_dtype=a.kv, indexer_kv=a.indexer_kv, enforce_eager=True, speculative=None, max_model_len=a.max_model_len, max_num_seqs=1, prefix_caching=False, moe_backend=a.moe_backend),
        model_info=info,
        conventions=dict(
            bf16="stored as uint16 raw bits; dtype field says bfloat16 (np.load(...).view(ml_dtypes.bfloat16) or <<16 into float32)",
            calls="c0 = prefill forward, c1 and c2 = first two decode forwards (T=1)",
            positions_kept="[first_row_kept, T]: rows are token positions first_row_kept..T-1 of that forward; null for non per-token tensors",
            hc_layout="4H state is [T, 4*2048], HC stream outer, hidden inner (stream s = columns s*2048:(s+1)*2048)",
        ),
        prompts={},
    )
    for name, spec in prompts.items():
        manifest["prompts"][name] = run_prompt(llm, name, spec, a.out)
        with open(os.path.join(a.out, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=1)
    tot = sum(e["bytes"] for p in manifest["prompts"].values() for e in p["tensors"].values())
    manifest["total_tensor_bytes"] = tot
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"DONE total tensor bytes {tot/1e9:.2f} GB -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
