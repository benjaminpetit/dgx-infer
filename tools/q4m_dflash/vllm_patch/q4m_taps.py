"""Aux hidden-state (EAGLE3 / DFlash tap) helpers for the Qwen4 model, installed by apply_patch.py as
vllm/q4m_dflash_patch/taps.py.  Pure torch (no vllm import at module level), so it is unit-tested on CPU.

Semantics.  The DFlash2 drafter asks for `target_layer_ids` [19, 23, 27, 31, 35]; vLLM adds 1
(`get_eagle3_aux_layers_from_config`) and hands (20, 24, 28, 32, 36) to `set_aux_hidden_state_layers`.  For a standard
decoder `id` means "the hidden state entering layer id" (= the output of layer id - 1).  Qwen4 layers carry a 4-stream
hyper-connection state, so "the state entering layer L" has to be reduced to one [T, 2048] row.  Tap kinds
(env Q4M_DFLASH_TAP, read once when the aux layers are set; the tap is exact per kind, only the proposals depend on it):

  block_input      (default) the attention-side HC mix of layer L's input: `block_input` of
                   attn_hyper_connection.combine_and_mix in layer L = the quantity the recipe's patch is said to capture and
                   the quantity the plan assumes (tools/q4m_dflash plan 1.2 item 1, S0-b).  Layer index = id.
  out_mean         mean over the 4 streams of the materialised state entering layer L (= output of layer L - 1).
  out_sum          sum over the 4 streams of the same state.
  mlp_block_input  the MLP-side HC mix (block_input of mlp_hyper_connection) of layer L - 1 (same point in the stack,
                   the MLP-side mix of the layer whose output the other kinds read).  Layer index = id - 1.

The capture lives in the layer forward and is RETURNED (4th element) instead of being stashed on the module, so it also works
under CUDA graphs: the tap tensors are ordinary outputs of the captured region.
"""
from __future__ import annotations

import os

import torch

# kind -> (decoder-layer tap kind, layer index offset relative to the aux id)
KINDS = {
    "block_input": ("attn_block_input", 0),
    "out_mean": ("state_mean", 0),
    "out_sum": ("state_sum", 0),
    "mlp_block_input": ("mlp_block_input", -1),
}
ENV = "Q4M_DFLASH_TAP"


def tap_name() -> str:
    name = os.environ.get(ENV, "block_input")
    if name not in KINDS:
        raise ValueError(f"{ENV}={name!r}: expected one of {sorted(KINDS)}")
    return name


def reduce_state(state: torch.Tensor, hc_count: int, kind: str) -> torch.Tensor:
    """state [T, hc_count * H] (the materialised multi-stream state) -> [T, H] bf16 (fp32 accumulation)."""
    t, w = state.shape
    s = state.view(t, hc_count, w // hc_count).float()
    out = s.mean(dim=1) if kind == "state_mean" else s.sum(dim=1)
    return out.to(state.dtype)


def plan(aux_layers, num_layers: int, name: str | None = None) -> dict[int, str]:
    """layer index -> decoder-layer tap kind for the given aux ids (sorted ascending, so the returned taps are in id order)."""
    name = name or tap_name()
    kind, off = KINDS[name]
    out: dict[int, str] = {}
    for a in sorted(set(int(x) for x in aux_layers)):
        li = a + off
        if not 0 <= li < num_layers:
            raise ValueError(f"aux layer id {a} with tap {name!r} maps to layer {li}, outside 0..{num_layers - 1}")
        if li in out:
            raise ValueError(f"two aux ids map to layer {li}")
        out[li] = kind
    return out


def configure(model, aux_layers) -> None:
    """Set `q4m_tap_kind` on the decoder layers of a Qwen4ExpModel for the aux ids.  Called from
    Qwen4ExpModel._set_aux_hidden_state_layers (patched in)."""
    if getattr(model, "use_hc_sequence_parallel", False):
        raise RuntimeError("Q4M DFlash taps: HC sequence parallelism is not supported")
    n = len(model.layers)
    p = plan(aux_layers, n)
    for i, layer in enumerate(model.layers):
        if hasattr(layer, "q4m_tap_kind"):
            layer.q4m_tap_kind = p.get(i)
    try:
        from vllm.logger import init_logger

        init_logger(__name__).info("Q4M DFlash taps: kind=%s aux ids=%s -> layers %s", tap_name(), tuple(aux_layers), p)
    except Exception:  # CPU tests
        print("Q4M DFlash taps:", tap_name(), tuple(aux_layers), p)
