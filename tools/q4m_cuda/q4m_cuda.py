"""CudaModel: drop-in stand-in for tools/q4m_ref/ref_forward.RefModel backed by the CUDA reference engine `_dgxi_q4m.Engine`
(csrc/engine_q4m, docs/qwen4_plan.md Q2). It exposes the subset of the RefModel interface that the Q1 gate scripts use
(`layer`, `moe`, `linear`, `forward`, `generate`, `logits_of`, `mtp_forward`, `taps`/`tap`, `gdn_state`, `ple`, `reset`), so
q4m_gates.teacher_forced / accumulated / greedy run unchanged against the engine. bf16 crosses the boundary as uint16 bits."""
import os
import re
import sys

import numpy as np
import torch

BF = torch.bfloat16
P_ = "model.language_model."


def to_u16(t):
    return t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def from_u16(a, dev="cuda"):
    return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(BF).to(dev)


def tap_to_torch(a, dev):
    if a.dtype == np.uint16:
        return from_u16(a, dev)
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev)


class _GdnState:
    def __init__(self, m):
        self.m = m

    def __contains__(self, L):
        return L in self.m.gdn_layers

    def __getitem__(self, L):
        c, s = self.m.eng.gdn_state(L)
        return from_u16(c, self.m.dev), torch.from_numpy(s).to(self.m.dev)


class CudaModel:
    def __init__(self, model_dir, device="cuda", kv_fp8=False, moe_mode=0, max_seq=8192, layers=None, mtp=True, ple=True,
                 experts=True, arena_mib=6144, fast=False, chunk=8192, pf_opts=None):
        import _dgxi_q4m
        self.q = _dgxi_q4m
        cfg = self.q.config(model_dir)
        self.dev = device
        self.H, self.S, self.L = cfg["H"], 4, cfg["n_layers"]
        self.is_attn = [(i + 1) % 4 == 0 for i in range(self.L)]
        self.gdn_layers = [i for i in range(self.L) if not self.is_attn[i] and (layers is None or i in layers)]
        self.eng = self.q.Engine(model_dir, layers=list(layers or []), ple=ple, mtp=mtp, experts=experts, max_seq=max_seq,
                                 kv_fp8=kv_fp8, moe_mode=moe_mode, arena_mib=arena_mib)
        self.kv_fp8 = kv_fp8
        # Q4: fast chunked prefill kernels (layer / moe / forward with T > 1 run on them; T == 1 decode stays on the Q2 reference path)
        self.fast = fast
        self.chunk = chunk
        if fast:
            self.eng.pf_configure(**(pf_opts or {}))
        self.taps = {}
        self._tap = False
        self.last_state = None
        self.gdn_state = _GdnState(self)
        self.ple = dict(scale=torch.tensor([self.eng.ple_scale()], dtype=torch.float32).to(BF))
        self.kv = {}

    # tap flag mirrors RefModel.tap
    @property
    def tap(self):
        return self._tap

    @tap.setter
    def tap(self, v):
        self._tap = bool(v)
        self.eng.set_tap(self._tap)

    def _collect(self):
        for k, v in self.eng.take_taps().items():
            self.taps[k] = tap_to_torch(v, self.dev)

    def reset(self):
        self.eng.reset()
        self.eng.mtp_reset()
        self.taps = {}

    def set_moe_mode(self, mode):
        self.eng.set_moe_mode(mode)

    def layer(self, L, X, ids, pos):
        torch.cuda.synchronize()
        fn = self.eng.layer_fast if self.fast else self.eng.layer
        out = fn(L, to_u16(X), ids.cpu().numpy().astype(np.int64), int(pos[0]))
        self._collect()
        return from_u16(out, self.dev)

    def moe(self, L, x):
        torch.cuda.synchronize()
        r, s, g = (self.eng.moe_fast if self.fast else self.eng.moe)(L, to_u16(x))
        self._collect()
        return from_u16(r, self.dev), from_u16(s, self.dev), from_u16(g, self.dev)

    def linear(self, base, x, act_quant=True):
        mt = re.match(rf"{re.escape(P_)}layers\.(\d+)\.linear_attn\.out_proj$", base)
        assert mt, base
        L = int(mt.group(1))
        r = self.eng.linear(L, "gdn.out", to_u16(x), x.shape[-1])
        return from_u16(r, self.dev)

    def forward(self, ids, start_pos=None):
        torch.cuda.synchronize()
        idn = ids.cpu().numpy().astype(np.int64)
        sp = -1 if start_pos is None else int(start_pos)
        if self.fast and idn.shape[0] > 1:
            h, x4 = self.eng.prefill(idn, sp, self.chunk, int(idn.shape[0]))
        else:
            h, x4 = self.eng.forward(idn, sp)
        self._collect()
        blk = from_u16(h, self.dev)
        self.last_state = from_u16(x4, self.dev)
        lg = from_u16(self.eng.logits(h[-1:]), self.dev)
        if self._tap:
            self.taps["logits"] = lg
        return blk, lg

    def logits_of(self, hidden):
        out = []
        for s0 in range(0, hidden.shape[0], 256):
            out.append(from_u16(self.eng.logits(to_u16(hidden[s0:s0 + 256])), self.dev))
        return torch.cat(out, 0)

    def argmax_of(self, hidden):
        return torch.from_numpy(self.eng.argmax_logits(to_u16(hidden)))

    def mtp_forward(self, ids, X4, pos):
        sh, x2 = self.eng.mtp_forward(ids.cpu().numpy().astype(np.int64), to_u16(X4), int(pos[0]))
        return from_u16(sh, self.dev), from_u16(x2, self.dev)

    def generate(self, ids, n_new):
        self.reset()
        blk, lg = self.forward(torch.tensor(ids, dtype=torch.int64))
        out = []
        for _ in range(n_new):
            nxt = int(torch.argmax(lg[0].float()))
            out.append(nxt)
            blk, lg = self.forward(torch.tensor([nxt], dtype=torch.int64))
        return out
