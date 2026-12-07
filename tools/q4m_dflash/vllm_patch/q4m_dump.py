"""Per-round dump hook for the vLLM DFlash / DFlash2 speculator (S1 of docs/qwen4_dflash_plan.md).  Installed by
apply_patch.py as vllm/q4m_dflash_patch/dump.py and called from three places patched into the speculators:

  dflash/speculator.py  DFlashSpeculator.propose   begin_round(...)   after prepare_dflash_inputs (context positions, query
                                                                      layout are filled), before the context step
                                                  end_round(...)      before the final `return self.draft_tokens[:num_reqs]`
  dflash2/speculator.py DFlash2Speculator._prepare_candidates         stash_candidates(...)  (candidate ids, unary logits,
                                                                      edge rows, the drafter's final hidden rows)

Enabled by the env var Q4M_DFLASH_DUMP_DIR (unset: every function returns at once).  One file per propose call
(<dir>/<case>/r<NNNNNN>.pt, torch.save of a dict), <case> = first line of <dir>/CASE (the driver rewrites it before each
request).  The candidate / edge tensors are only available when the drafter runs eagerly (a FULL CUDA graph replay does not
execute Python); end_round then writes `edges = None` and the analysis refuses such a dump.  Run the window with
--enforce-eager (s1_window.sh does).

Round semantics (dflash/speculator.py _prepare_dflash_inputs_kernel): call N receives the verification result of the drafts
proposed in call N-1: num_sampled = accepted + 1 (the bonus / corrected token), num_rejected = scheduled - num_sampled.  The
rows of the target forward that are KEPT as drafter context are [qs, qs + n_valid), n_valid = scheduled - num_rejected; their
tap rows are aux_hidden_states[i][qs : qs + n_valid] concatenated over the taps.  The query block is the anchor (the token just
sampled = last_sampled) followed by k MASK rows at positions last_valid_pos + 1 + j.

Saved per request (all CPU tensors):
  taps           [n, n_taps * 2048] (model dtype, bf16) the last <= MAX_ROWS kept rows;  ctx_pos [n] their positions;
  ctx_total      number of kept rows before the cut;  ctx_cut = rows dropped from the front (contexts older than the window)
  anchor         bonus token (query row 0);  last_valid_pos;  num_scheduled / num_sampled / num_rejected;  is_prefill
  verified_ids   the ids of the target rows of this call (pending token + the drafts that were verified)
  draft_tokens   [k] the drafts proposed now;  cand_ids [k, 16];  unary [k, 16];  edges [k, 16, 16] fp32;  realised [k, 16];
  hidden         [k, 2048] the drafter's final-normed rows 1..k (what the head and the selector read)
"""
from __future__ import annotations

import os

DIR = os.environ.get("Q4M_DFLASH_DUMP_DIR") or ""
MAX_ROWS = int(os.environ.get("Q4M_DFLASH_DUMP_MAX_ROWS", "2304"))  # window 2048 + one block, rounded up
_S = {"n": 0, "pending": None, "cand": None, "cand_round": -1}


def enabled() -> bool:
    return bool(DIR)


def _case() -> str:
    try:
        with open(os.path.join(DIR, "CASE")) as f:
            c = f.readline().strip()
        return c or "nocase"
    except OSError:
        return "nocase"


def begin_round(spec, input_batch, aux_hidden_states, num_sampled, num_rejected, last_sampled, next_prefill_tokens, dummy_run=False):
    if not DIR or dummy_run:
        _S["pending"] = None
        return
    import torch

    R = int(input_batch.num_reqs)
    qsl = [int(x) for x in input_batch.query_start_loc_np[: R + 1]]
    ns = [int(x) for x in num_sampled[:R].tolist()]
    nr = [int(x) for x in num_rejected[:R].tolist()]
    idx = [int(x) for x in input_batch.idx_mapping_np[:R]]
    nq = int(spec.num_query_per_req)
    reqs = []
    for r in range(R):
        qs, qe = qsl[r], qsl[r + 1]
        nvalid = qe - qs - nr[r]
        lo = max(qs, qs + nvalid - MAX_ROWS)
        taps = None
        if aux_hidden_states:
            taps = torch.cat([h[lo : qs + nvalid] for h in aux_hidden_states], dim=-1).detach().cpu().clone()
        ctx_pos = spec.context_positions[lo : qs + nvalid].detach().cpu().clone()
        src = last_sampled if ns[r] > 0 else next_prefill_tokens
        anchor = int(src[idx[r]].item())
        qpos = spec.input_buffers.positions[r * nq : (r + 1) * nq].detach().cpu().clone()
        qids = spec.input_buffers.input_ids[r * nq : (r + 1) * nq].detach().cpu().clone()
        reqs.append(
            dict(
                taps=taps,
                ctx_pos=ctx_pos,
                ctx_total=nvalid,
                ctx_cut=lo - qs,
                anchor=anchor,
                last_valid_pos=int(ctx_pos[-1]) if len(ctx_pos) else -1,
                query_pos=qpos,
                query_ids=qids,
                num_scheduled=qe - qs,
                num_sampled=ns[r],
                num_rejected=nr[r],
                is_prefill=bool(input_batch.is_prefilling_np[r]) if hasattr(input_batch, "is_prefilling_np") else None,
                verified_ids=input_batch.input_ids[qs:qe].detach().cpu().clone(),
                req_id=str(input_batch.req_ids[r]) if getattr(input_batch, "req_ids", None) else None,
            )
        )
    _S["pending"] = reqs
    _S["cand"] = None


def stash_candidates(spec, candidate_ids, unary_logits, scores, hidden_states):
    """References only (no sync): this also runs during warm-up and, under a graph, at capture time."""
    if not DIR:
        return
    _S["cand"] = (candidate_ids, unary_logits, scores, hidden_states)
    _S["cand_round"] = _S["n"]


def end_round(spec, num_reqs):
    reqs = _S.get("pending")
    if not DIR or reqs is None:
        return
    import torch

    R = min(int(num_reqs), len(reqs))
    drafts = spec.draft_tokens[:R].detach().cpu().clone()
    cand = _S["cand"] if _S["cand_round"] == _S["n"] else None
    realised = None
    if hasattr(spec, "candidate_sampler"):
        realised = spec.candidate_sampler.scores[:R].detach().cpu().clone()
    k = int(spec.num_speculative_steps)
    for r in range(R):
        q = reqs[r]
        q["draft_tokens"] = drafts[r]
        q["realised"] = realised[r] if realised is not None else None
        if cand is not None:
            cid, un, sc, hs = cand
            q["cand_ids"] = cid[r].detach().cpu().clone()
            q["unary"] = un.reshape(cid.shape)[r].detach().cpu().clone()
            q["edges"] = sc[r].detach().cpu().clone()
            q["hidden"] = hs[r].detach().cpu().clone()
        else:
            q["cand_ids"] = q["unary"] = q["edges"] = q["hidden"] = None
    case = _case()
    d = os.path.join(DIR, case)
    os.makedirs(d, exist_ok=True)
    n = _S["n"]
    torch.save(
        dict(round=n, case=case, k=k, nq=int(spec.num_query_per_req), tap=os.environ.get("Q4M_DFLASH_TAP", "block_input"), reqs=reqs[:R]),
        os.path.join(d, f"r{n:06d}.pt.tmp"),
    )
    os.replace(os.path.join(d, f"r{n:06d}.pt.tmp"), os.path.join(d, f"r{n:06d}.pt"))
    _S["n"] = n + 1
    _S["pending"] = None
