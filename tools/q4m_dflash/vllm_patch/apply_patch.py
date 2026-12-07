#!/usr/bin/env python3
"""Our own minimal vLLM patch for DFlash / DFlash2 on Qwen4 (S1 of docs/qwen4_dflash_plan.md).  Written from the vLLM sources of
vllm/vllm-openai:qwen4-arm64-cu132 (copies in third_party/ref_qwen4/vllm_image/); nothing from the recipe repo is used.

It edits the vllm package inside a (throwaway, `docker run --rm`) container, by exact string anchors, and refuses to run when an
anchor is missing or not unique.  Idempotent.  The image itself is never modified.

  python3 apply_patch.py --root /usr/local/lib/python3.14/dist-packages/vllm [--dry-run]

What it changes:
 (a) vllm/models/qwen4_exp/nvidia/model.py   EAGLE3-style aux hidden-state interface for Qwen4:
       * Qwen4ExpModel gets EagleModelMixin (aux_hidden_state_layers, _set_aux_hidden_state_layers) and returns
         (hidden_states, [tap per aux layer]) when taps are configured;
       * Qwen4ExpDecoderLayer returns a 4th element (the tap) only on tapped layers (attribute q4m_tap_kind);
       * Qwen4ExpForCausalLM gets SupportsEagle3 + set_aux_hidden_state_layers; Qwen4ExpForConditionalGeneration (the class the
         checkpoint's `Qwen4MoeForConditionalGeneration` resolves to) forwards it to its language model;
       * tap point selected by env Q4M_DFLASH_TAP = block_input (default) | out_mean | out_sum | mlp_block_input
         (vllm/q4m_dflash_patch/taps.py documents the four).
 (b) vllm/v1/worker/gpu/spec_decode/dflash/speculator.py, dflash2/speculator.py   three calls into vllm/q4m_dflash_patch/dump.py
       (per-round dump of tap rows, positions, anchor, candidates, unary logits, edge rows, drafts, accepted counts), active only
       when env Q4M_DFLASH_DUMP_DIR is set.
 (c) installs vllm/q4m_dflash_patch/{__init__,taps,dump}.py.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import py_compile
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = "q4m_dflash_patch"

MODEL = "models/qwen4_exp/nvidia/model.py"
DFLASH = "v1/worker/gpu/spec_decode/dflash/speculator.py"
DFLASH2 = "v1/worker/gpu/spec_decode/dflash2/speculator.py"

# sha256 of the unpatched files of the image (checked, a mismatch is a warning: the anchors decide)
ORIG_SHA = {
    MODEL: "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb",
    DFLASH: "509a4d2e84f41f3d0e60e23fca634bd0d48680740fc785af094724e55aed4a20",
    DFLASH2: "4da44961cbf751814360b36137a94366647aa3e0d4106d56f53407b3ab116f80",
}

EDITS: dict[str, list[tuple[str, str]]] = {
    MODEL: [
        # --- imports
        (
            "    MultiModalEmbeddings,\n    SupportsHCSP,",
            "    EagleModelMixin,\n    MultiModalEmbeddings,\n    SupportsEagle3,\n    SupportsHCSP,",
        ),
        (
            "from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm\n",
            "from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm\n"
            "from vllm.q4m_dflash_patch import taps as q4m_taps  # q4m_dflash_patch\n",
        ),
        # --- decoder layer: attribute, tap capture, 4th return element
        (
            "        self.config = config\n        self.layer_type = layer_type\n",
            "        self.config = config\n        self.layer_type = layer_type\n"
            "        self.q4m_tap_kind: str | None = None  # set by q4m_taps.configure (q4m_dflash_patch)\n",
        ),
        (
            "        else:\n            hidden_states, block_input, injection = attn_hc.mix(hidden_states)\n",
            "        else:\n            hidden_states, block_input, injection = attn_hc.mix(hidden_states)\n"
            "        # q4m_dflash_patch: DFlash taps. `hidden_states` is the materialised multi-stream state entering this layer\n"
            "        # (= the output of the previous layer), `block_input` the attention-side HC mix of it.\n"
            "        q4m_tap = None\n"
            "        if self.q4m_tap_kind == \"attn_block_input\":\n"
            "            q4m_tap = block_input.clone()\n"
            "        elif self.q4m_tap_kind in (\"state_mean\", \"state_sum\"):\n"
            "            q4m_tap = q4m_taps.reduce_state(hidden_states, self.config.hc_count, self.q4m_tap_kind)\n",
        ),
        (
            "        hidden_states, block_input, injection = mlp_hc.combine_and_mix(\n"
            "            hidden_states, attn_out, injection\n"
            "        )\n",
            "        hidden_states, block_input, injection = mlp_hc.combine_and_mix(\n"
            "            hidden_states, attn_out, injection\n"
            "        )\n"
            "        if self.q4m_tap_kind == \"mlp_block_input\":  # q4m_dflash_patch\n"
            "            q4m_tap = block_input.clone()\n",
        ),
        (
            "        return hidden_states, mlp_out, injection\n",
            "        if self.q4m_tap_kind is not None:  # q4m_dflash_patch\n"
            "            return hidden_states, mlp_out, injection, q4m_tap\n"
            "        return hidden_states, mlp_out, injection\n",
        ),
        # --- model: mixin, tap configuration, forward
        (
            "class Qwen4ExpModel(nn.Module):",
            "class Qwen4ExpModel(nn.Module, EagleModelMixin):",
        ),
        (
            "    def process_weights_after_loading(self) -> None:\n        buffers = (self.topk_indices_buffer",
            "    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:  # q4m_dflash_patch\n"
            "        EagleModelMixin._set_aux_hidden_state_layers(self, layers)\n"
            "        q4m_taps.configure(self, self.aux_hidden_state_layers)\n"
            "\n"
            "    def process_weights_after_loading(self) -> None:\n        buffers = (self.topk_indices_buffer",
        ),
        (
            "        block_output = None\n        injection = None\n        last_layer = None\n",
            "        block_output = None\n        injection = None\n        last_layer = None\n"
            "        q4m_aux: list[torch.Tensor] = []  # q4m_dflash_patch\n",
        ),
        (
            "            hidden_states, block_output, injection = layer(\n"
            "                hidden_states=hidden_states,\n"
            "                prev_block_output=block_output,\n"
            "                prev_injection=injection,\n"
            "                positions=positions,\n"
            "                input_ids=input_ids,\n"
            "                query_start_loc=query_start_loc,\n"
            "                ngram_context=ngram_context,\n"
            "            )\n",
            "            q4m_out = layer(  # q4m_dflash_patch: tapped layers return a 4th element\n"
            "                hidden_states=hidden_states,\n"
            "                prev_block_output=block_output,\n"
            "                prev_injection=injection,\n"
            "                positions=positions,\n"
            "                input_ids=input_ids,\n"
            "                query_start_loc=query_start_loc,\n"
            "                ngram_context=ngram_context,\n"
            "            )\n"
            "            if layer.q4m_tap_kind is not None:\n"
            "                hidden_states, block_output, injection, q4m_tap = q4m_out\n"
            "                q4m_aux.append(q4m_tap)\n"
            "            else:\n"
            "                hidden_states, block_output, injection = q4m_out\n",
        ),
        (
            "        return sample_hidden_states\n",
            "        if q4m_aux:  # q4m_dflash_patch: (final hidden, [tap per aux layer]) as the runner expects for EAGLE3 / DFlash\n"
            "            return sample_hidden_states, q4m_aux\n"
            "        return sample_hidden_states\n",
        ),
        # --- causal LM: SupportsEagle3 + setter
        (
            "    SupportsReplaySSM,\n):\n    # The QSA indexer",
            "    SupportsReplaySSM,\n    SupportsEagle3,\n):\n    # The QSA indexer",
        ),
        (
            "    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:\n        return self.model._mtp_hidden_buffer\n",
            "    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:\n        return self.model._mtp_hidden_buffer\n"
            "\n"
            "    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:  # q4m_dflash_patch\n"
            "        self.model._set_aux_hidden_state_layers(tuple(layers))\n"
            "\n"
            "    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:  # q4m_dflash_patch\n"
            "        n = len(self.model.layers)\n"
            "        return (2, n // 2, n - 3)\n",
        ),
        # --- conditional generation (the served architecture): forward to the language model
        (
            "        return self.language_model.get_mtp_target_hidden_states()\n",
            "        return self.language_model.get_mtp_target_hidden_states()\n"
            "\n"
            "    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:  # q4m_dflash_patch\n"
            "        self.language_model.set_aux_hidden_state_layers(layers)\n",
        ),
    ],
    DFLASH: [
        (
            "from vllm.v1.worker.utils import AttentionGroup, groups_with_metadata_builders\n",
            "from vllm.v1.worker.utils import AttentionGroup, groups_with_metadata_builders\n"
            "from vllm.q4m_dflash_patch import dump as q4m_dump  # q4m_dflash_patch\n",
        ),
        (
            "        if num_speculative_tokens == 0:\n"
            "            # No drafts are needed: store the context K/V to keep the drafter in\n",
            "        q4m_dump.begin_round(  # q4m_dflash_patch\n"
            "            self, input_batch, aux_hidden_states, num_sampled, num_rejected, last_sampled, next_prefill_tokens, dummy_run\n"
            "        )\n"
            "\n"
            "        if num_speculative_tokens == 0:\n"
            "            # No drafts are needed: store the context K/V to keep the drafter in\n",
        ),
        (
            "                cudagraph_runtime_mode=batch_desc.cg_mode,\n"
            "            )\n"
            "\n"
            "        return self.draft_tokens[:num_reqs]\n",
            "                cudagraph_runtime_mode=batch_desc.cg_mode,\n"
            "            )\n"
            "\n"
            "        q4m_dump.end_round(self, num_reqs)  # q4m_dflash_patch\n"
            "        return self.draft_tokens[:num_reqs]\n",
        ),
    ],
    DFLASH2: [
        (
            "from vllm.v1.worker.gpu.spec_decode.draft_logits import (\n    DraftLogitsCache,\n    draft_logits_row,\n)\n",
            "from vllm.v1.worker.gpu.spec_decode.draft_logits import (\n    DraftLogitsCache,\n    draft_logits_row,\n)\n"
            "from vllm.q4m_dflash_patch import dump as q4m_dump  # q4m_dflash_patch\n",
        ),
        (
            "        scores = self._score_candidates(\n"
            "            candidate_ids, unary_logits.view_as(candidate_ids), hidden_states\n"
            "        )\n"
            "        return candidate_ids, scores\n",
            "        scores = self._score_candidates(\n"
            "            candidate_ids, unary_logits.view_as(candidate_ids), hidden_states\n"
            "        )\n"
            "        q4m_dump.stash_candidates(  # q4m_dflash_patch\n"
            "            self, candidate_ids, unary_logits.view_as(candidate_ids), scores, hidden_states\n"
            "        )\n"
            "        return candidate_ids, scores\n",
        ),
    ],
}

CONFIG = "model_executor/models/config.py"
# the image refuses every speculative method but mtp / ngram for Qwen4Exp (Qwen4ExpForConditionalGenerationConfig.verify_and_update_config)
EDITS[CONFIG] = [(
    '            "ngram_gpu",\n        }:\n            raise NotImplementedError(\n                "Qwen4Exp speculative',
    '            "ngram_gpu",\n            "dflash",  # q4m_dflash_patch\n        }:\n            raise NotImplementedError(\n                "Qwen4Exp speculative',
)]

INSTALL = {"q4m_taps.py": "taps.py", "q4m_dump.py": "dump.py"}


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def patch_text(rel: str, text: str) -> str:
    """Apply the edits of one file to its text (pure function, used by the CPU tests too)."""
    if MARK in text:
        return text  # already patched
    for i, (old, new) in enumerate(EDITS[rel]):
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{rel}: edit #{i} anchor matches {n} times (expected 1):\n{old}")
        text = text.replace(old, new)
    return text


def apply(root: str, dry: bool = False) -> list[str]:
    changed = []
    for rel in EDITS:
        path = os.path.join(root, rel)
        text = open(path).read()
        if MARK in text:
            print(f"[skip] {rel} already patched")
            continue
        if rel in ORIG_SHA and sha(path) != ORIG_SHA[rel]:
            print(f"[warn] {rel}: sha256 differs from the image the patch was written against", file=sys.stderr)
        out = patch_text(rel, text)
        compile(out, path, "exec")  # syntax check before anything is written
        if not dry:
            open(path, "w").write(out)
            py_compile.compile(path, doraise=True)
        changed.append(rel)
        print(f"[ok] {rel}: {len(EDITS[rel])} edits")
    pkg = os.path.join(root, MARK)
    if not dry:
        os.makedirs(pkg, exist_ok=True)
        open(os.path.join(pkg, "__init__.py"), "w").close()
        for src, dst in INSTALL.items():
            shutil.copyfile(os.path.join(HERE, src), os.path.join(pkg, dst))
            py_compile.compile(os.path.join(pkg, dst), doraise=True)
    print(f"[ok] installed {MARK}/ ({', '.join(INSTALL.values())})" + (" (dry run, nothing written)" if dry else ""))
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/usr/local/lib/python3.14/dist-packages/vllm")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    apply(a.root, a.dry_run)


if __name__ == "__main__":
    main()
