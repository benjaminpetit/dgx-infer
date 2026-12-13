// Q9 concurrency: per-sequence state slots (docs/qwen4_concurrency_plan.md stage 1).
//
// One sequence's state = position + PLE context + KV caches of the 10 attention layers and the MTP drafter + GDN conv history and recurrent state of the 30
// linear layers + PLE history + the fast-decode compressed keys + the prefill's compressed keys + the speculative state (SpecDev block, GDN ping-pong buffers,
// drafter compressed keys, drafter row, sampler counts / prompt bitmap, CUDA graphs that bake these pointers). The single-sequence code of the engine
// (prefill, spec_begin / spec_cycle, snapshots, the cache) works on the "bound" slot, whose state lives in the ordinary members; slot_bind(i) exchanges it
// with the parked copy in slots_ (pointer swaps, no device traffic). Buffers never move, so a graph captured while slot i is bound stays valid whenever
// slot i is bound again; the batched verify (spec_batch.cpp) parks the bound slot and reads every slot from slots_.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_ctx.hpp"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/spec_ctx.hpp"

namespace q4m {

int Engine::slot_cap(int i) const {
  if (i < 0 || i >= n_slots_) throw std::runtime_error("slot_cap: no such slot");
  if (i == cur_) return live_cap();
  return slots_.at(i).cap ? slots_.at(i).cap : cfg_.max_seq;
}

bool Engine::slot_done(int i) const {
  if (i < 0 || i >= std::max(n_slots_, 1)) throw std::runtime_error("slot_done: no such slot");
  if (slots_.empty() || i == cur_) return spec_ && spec_->done;
  return slots_.at(i).x->done;
}

size_t Engine::slot_bytes(int cap) const {
  size_t n_attn = 0, n_gdn = 0;
  for (int L = 0; L < c_.n_layers; ++L) {
    if (!w_.layers[L].loaded) continue;
    if (w_.layers[L].is_attn) ++n_attn;
    else ++n_gdn;
  }
  const size_t kvn = n_attn + (w_.mtp.loaded ? 1 : 0);
  const size_t kv = kvn * ((size_t)cap * NKV * HD * 2 * 2 + (size_t)cap * IDX_D * 2);
  const size_t ckb = (size_t)(cap / IDX_G + 1) * IDX_D * 2;
  const size_t ck = n_attn * ckb * 2 + ckb;  // decode keys + the prefill's keys per attention layer, the drafter's keys
  const size_t gdn = n_gdn * ((size_t)3 * GDN_C * 2 + (size_t)GDN_NV * 128 * 128 * 4 * 2);  // hist, S, S2
  return kv + ck + gdn + (size_t)9 * H4 * 2;
}

void Engine::slot_swap(Slot& s) {
  std::swap(pos_, s.pos);
  std::swap(ple_ctx_[0], s.ple_ctx[0]);
  std::swap(ple_ctx_[1], s.ple_ctx[1]);
  kv_.swap(s.kv);
  gdn_.swap(s.gdn);
  std::swap(ple_hist_, s.ple_hist);
  std::swap(live_cap_, s.cap);
  SlotX& x = *s.x;
  if (fast_) {
    FastCtx& f = *fast_;
    f.ck.swap(x.ck);
    std::swap(f.ck_pos, x.ck_pos);
    std::swap(f.gexec, x.gexec);
    std::swap(f.g_pdl_key, x.g_pdl_key);
    std::swap(f.g_fp8_key, x.g_fp8_key);
    std::swap(f.gexec_s, x.gexec_s);  // SH2
    std::swap(f.gs_pdl_key, x.gs_pdl_key);
    std::swap(f.gs_fp8_key, x.gs_fp8_key);
  }
  if (pf_) pf_slot_swap(x);
  if (spec_) {
    SpecCtx& S = *spec_;
    S.S2.swap(x.S2);
    std::swap(S.mck, x.mck);
    S.graphs.swap(x.graphs);
    std::swap(S.gpdl, x.gpdl);
    std::swap(S.gfp8, x.gfp8);
    std::swap(S.nd, x.nd);
    std::swap(S.gnd, x.gnd);
    std::swap(S.o, x.o);
    std::swap(S.active, x.active);
    std::swap(S.done, x.done);
    std::swap(S.fatal, x.fatal);
    std::swap(S.T_next, x.T_next);
    std::swap(S.K_next, x.K_next);
    std::swap(S.last, x.last);
    std::swap(S.ms_cycles, x.ms_cycles);
    std::swap(S.ms_begin, x.ms_begin);
    std::swap(S.n_cycles, x.n_cycles);
    std::swap(S.n_tokens, x.n_tokens);
    std::swap(S.n_rows, x.n_rows);
    for (int i = 0; i < 8; ++i) {
      std::swap(S.alpha_num[i], x.alpha_num[i]);
      std::swap(S.alpha_den[i], x.alpha_den[i]);
    }
    std::swap(S.sampling, x.sampling);
    std::swap(S.samp_ready, x.samp_ready);
    std::swap(S.df, x.df);  // S2 (DFlash2): which drafter the sequence in this slot uses
    std::swap(S.df_k, x.df_k);
    std::swap(S.pld, x.pld);  // PLD1
    std::swap(S.pld_noq, x.pld_noq);
    std::swap(S.pst, x.pst);  // PLD2
    std::swap(S.run, x.run);
  }
}

int Engine::slot_nd(int sl) const {
  if (slots_.empty() || !spec_ || sl < 0 || sl >= n_slots_) return spec_ ? spec_->nd : 0;
  return sl == cur_ ? spec_->nd : slots_[sl].x->nd;  // the bound slot's fields live in SpecCtx (slot_swap)
}

void Engine::slot_park() {
  if (cur_ < 0 || slots_.empty()) return;
  slot_swap(slots_.at(cur_));
  cur_ = -1;
}

void Engine::slot_bind(int i) {
  if (slots_.empty()) {
    if (i == 0) return;
    throw std::runtime_error("slot_bind: slots_init was not called");
  }
  if (i < 0 || i >= n_slots_) throw std::runtime_error("slot_bind: no such slot");
  if (cur_ == i) return;
  if (cur_ >= 0) slot_swap(slots_.at(cur_));
  slot_swap(slots_.at(i));
  cur_ = i;
  if (spec_) {
    SpecCtx& S = *spec_;
    S.dev = S.devB + i;
    S.mx2 = S.mx2B + (size_t)i * H4;
    S.samp = S.sampB + i;
    S.counts = S.countsB + (size_t)i * VOCAB;
    S.pbits = S.pbitsB + (size_t)i * (VOCAB / 32 + 2);
    S.qtok = S.qtokB + (size_t)i * 8 * VOCAB;
  }
}

void Engine::slots_init(int n, int cap_other) {
  if (n < 1 || n > kMaxSlots) throw std::runtime_error("slots_init: 1 to 4 slots");
  if (!slots_.empty()) throw std::runtime_error("slots_init: already initialised");
  if (cap_other < 256) throw std::runtime_error("slots_init: slot capacity must be >= 256 rows");
  cap_other = std::min(cap_other, cfg_.max_seq);
  fast_alloc();
  spec_alloc();
  df_autoload();  // S2: fail fast at startup if DFlash is the default drafter and cannot be loaded
  DevMemTag tag("slot");
  // review 3 (q10 M3): strong exception safety: a failed allocation (OOM) leaves the engine exactly as it was (one slot, nothing half-built, slots_init callable again)
  try {
  slots_.resize(n);
  for (auto& s : slots_) s.x = std::make_shared<SlotX>();
  n_slots_ = n;
  cur_ = 0;
  live_cap_ = cfg_.max_seq;
  slots_[0].cap = 0;
  for (int i = 1; i < n; ++i) {
    Slot& sl = slots_[i];
    SlotX& x = *sl.x;
    sl.cap = cap_other;
    sl.ple_ctx[0] = sl.ple_ctx[1] = c_.eos;
    auto mkkv = [&](AttnCache& k) {
      k.kc = DeviceBuffer::alloc((size_t)cap_other * NKV * HD * 2);
      k.vc = DeviceBuffer::alloc((size_t)cap_other * NKV * HD * 2);
      k.raw = DeviceBuffer::alloc((size_t)cap_other * IDX_D * 2);
    };
    const size_t ckb = (size_t)(cap_other / IDX_G + 1) * IDX_D * 2;
    for (int L = 0; L < c_.n_layers; ++L) {
      if (!w_.layers[L].loaded) continue;
      if (w_.layers[L].is_attn) {
        mkkv(sl.kv[L]);
        x.ck[L] = DeviceBuffer::alloc(ckb);
      } else {
        GdnState& g = sl.gdn[L];
        g.hist = DeviceBuffer::alloc((size_t)3 * GDN_C * 2);
        g.S = DeviceBuffer::alloc((size_t)GDN_NV * 128 * 128 * 4);
        CUDA_CHECK(cudaMemset(g.hist.ptr, 0, g.hist.bytes));
        CUDA_CHECK(cudaMemset(g.S.ptr, 0, g.S.bytes));
        x.S2[L] = DeviceBuffer::alloc((size_t)GDN_NV * 128 * 128 * 4);
      }
    }
    if (w_.mtp.loaded) {
      mkkv(sl.kv[c_.n_layers]);
      x.mck = DeviceBuffer::alloc(ckb);
    }
    sl.ple_hist = DeviceBuffer::alloc((size_t)9 * H4 * 2);
    CUDA_CHECK(cudaMemset(sl.ple_hist.ptr, 0, sl.ple_hist.bytes));
    x.ck_pos = -1;
    x.nd = spec_->nd;
    x.gnd = spec_->gnd;
    x.gpdl = spec_->gpdl;
    x.gfp8 = spec_->gfp8;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  } catch (...) {
    cudaGetLastError();
    slots_.clear();
    n_slots_ = 1;
    cur_ = 0;
    live_cap_ = 0;
    throw;
  }
}

void Engine::pages_copy(int src, int dst, int p0, int n) {
  if (n <= 0 || src == dst) return;
  if (src < 0 || dst < 0 || src >= n_slots_ || dst >= n_slots_) throw std::runtime_error("pages_copy: no such slot");
  const size_t rows_hi = (size_t)(p0 + n) * kPageRows;
  if (p0 < 0 || rows_hi > (size_t)slot_cap(src) || rows_hi > (size_t)slot_cap(dst)) throw std::runtime_error("pages_copy: page range out of bounds");
  CUDA_CHECK(cudaDeviceSynchronize());
  auto& ks = slot_kv(src);
  auto& kd = slot_kv(dst);
  auto cp = [&](void* d, const void* s, size_t row_bytes) {
    const size_t blk = (size_t)kPageRows * row_bytes;
    CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(d) + (size_t)p0 * blk, static_cast<const uint8_t*>(s) + (size_t)p0 * blk, (size_t)n * blk, cudaMemcpyDeviceToDevice));
  };
  for (auto& [L, c] : ks) {
    AttnCache& d = kd.at(L);
    cp(d.kc.ptr, c.kc.ptr, (size_t)NKV * HD * 2);
    cp(d.vc.ptr, c.vc.ptr, (size_t)NKV * HD * 2);
    cp(d.raw.ptr, c.raw.ptr, (size_t)IDX_D * 2);
  }
}

// review 2 (H2): moves the decoding sequence of slot src into the free slot dst. Both slots are parked (nothing is bound afterwards). Everything a sequence owns is
// copied (the list of slot_swap, minus the per-slot graphs and device blocks that stay with their slot): the destination's graphs bake the destination's blocks.
void Engine::slot_move(int src, int dst, int new_max_new) {
  if (slots_.empty() || src == dst || src < 0 || dst < 0 || src >= n_slots_ || dst >= n_slots_) throw std::runtime_error("slot_move: bad slots");
  if (!spec_) throw std::runtime_error("slot_move: no speculation state");
  slot_park();
  Slot& A = slots_.at(src);
  Slot& B = slots_.at(dst);
  SlotX& xa = *A.x;
  SlotX& xb = *B.x;
  const int cap_s = slot_cap(src), cap_d = slot_cap(dst);
  if (!xa.active) throw std::runtime_error("slot_move: the source sequence is not decoding");
  if (xb.active) throw std::runtime_error("slot_move: the destination slot is busy");
  if (xa.fatal) throw std::runtime_error("slot_move: the source sequence has failed");  // review 4 (H2)
  SpecCtx& S = *spec_;
  CUDA_CHECK(cudaDeviceSynchronize());
  // review 4 (C1): A.pos / pos_ is only written by the prefill and by spec_end; the live position of a decoding sequence is the SpecDev block of its slot
  SpecDev h{};
  CUDA_CHECK(cudaMemcpy(&h, S.devB + src, sizeof h, cudaMemcpyDeviceToHost));
  const int cur_pos = std::max(std::max(A.pos, (int)xa.last.pos), (int)h.pos);
  if (cur_pos + 64 > cap_d) throw std::runtime_error("slot_move: the destination slot is too small");
  const int rows_cap = std::min(cap_s, cap_d) / kPageRows * kPageRows;  // whole pages only
  if (cur_pos + 1 > rows_cap) throw std::runtime_error("slot_move: the committed rows do not fit in whole pages of both slots");
  const int rows = std::min(rows_cap, (cur_pos + 64 + kPageRows - 1) / kPageRows * kPageRows);
  pages_copy(src, dst, 0, rows / kPageRows);
  auto d2d = [&](const DeviceBuffer& from, DeviceBuffer& to, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(to.ptr, from.ptr, std::min(bytes, std::min(from.bytes, to.bytes)), cudaMemcpyDeviceToDevice));
  };
  for (auto& [L, g] : A.gdn) {
    GdnState& hs = B.gdn.at(L);
    d2d(g.hist, hs.hist, g.hist.bytes);
    d2d(g.S, hs.S, g.S.bytes);
    d2d(xa.S2.at(L), xb.S2.at(L), xa.S2.at(L).bytes);
  }
  d2d(A.ple_hist, B.ple_hist, A.ple_hist.bytes);
  for (auto& [L, c] : xa.ck) d2d(c, xb.ck.at(L), c.bytes);
  d2d(xa.mck, xb.mck, xa.mck.bytes);
  // device blocks of the speculation (per slot index): the SpecDev block (max_seq / max_new of the new slot), the drafter row, the sampler block, counts, prompt bits
  SpecDev hd = h;
  hd.max_seq = cap_d;
  hd.max_new = new_max_new;
  hd.done = 0;
  CUDA_CHECK(cudaMemcpy(S.devB + dst, &hd, sizeof hd, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(S.mx2B + (size_t)dst * H4, S.mx2B + (size_t)src * H4, (size_t)H4 * 2, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(S.sampB + dst, S.sampB + src, sizeof(SampDev), cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(S.countsB + (size_t)dst * VOCAB, S.countsB + (size_t)src * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(S.qtokB + (size_t)dst * 8 * VOCAB, S.qtokB + (size_t)src * 8 * VOCAB, (size_t)8 * VOCAB * 4, cudaMemcpyDeviceToDevice));  // M1: the pending drafts' q
  CUDA_CHECK(cudaMemcpy(S.pbitsB + (size_t)dst * (VOCAB / 32 + 2), S.pbitsB + (size_t)src * (VOCAB / 32 + 2), (size_t)(VOCAB / 32 + 2) * 4, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());
  // review 4 (H2): the host state of the destination changes only after every device copy has succeeded
  for (auto& [L, c] : A.kv) B.kv.at(L).len = (L == c_.n_layers) ? c.len : cur_pos;
  B.pos = cur_pos;
  B.ple_ctx[0] = A.ple_ctx[0];
  B.ple_ctx[1] = A.ple_ctx[1];
  vis_slot_move(src, dst);  // phase V: the sequence's mRoPE positions and rope offset
  xb.ck_pos = xa.ck_pos;
  xb.o = xa.o;
  xb.o.max_new = new_max_new;
  xb.active = xa.active;
  xb.done = false;
  xb.fatal = false;
  xb.T_next = xa.T_next;
  xb.K_next = xa.K_next;
  xb.ms_cycles = xa.ms_cycles;
  xb.ms_begin = xa.ms_begin;
  xb.n_cycles = xa.n_cycles;
  xb.n_tokens = xa.n_tokens;
  xb.n_rows = xa.n_rows;
  for (int i = 0; i < 8; ++i) {
    xb.alpha_num[i] = xa.alpha_num[i];
    xb.alpha_den[i] = xa.alpha_den[i];
  }
  xb.sampling = xa.sampling;
  xb.samp_ready = xa.samp_ready;
  xb.df = xa.df;  // S2
  if (df_owner_slot_ == src) df_owner_slot_ = dst;  // S3 review (S2 finding): ownership moves with the sequence
  xb.df_k = xa.df_k;
  xb.pld = std::move(xa.pld);  // PLD1
  xb.pld_noq = xa.pld_noq;
  xa.pld_noq = false;
  xb.pst = xa.pst;  // PLD2
  if (xb.pst.sk_slot == src) xb.pst.sk_slot = dst;  // review 4 (H2): the pending deferred chain flush follows the sequence
  if (xb.pst.ev_slot == src) xb.pst.ev_slot = dst;
  xa.pst = PldMtpSt();
  xb.nd = xa.nd;  // xb.gnd stays: the destination's graphs were captured for its own draft vocabulary (review 4 H2)
  xb.last = xa.last;
  xb.last.max_seq = cap_d;
  xb.last.max_new = new_max_new;
  xb.last.done = 0;
  // the source is free
  xa.active = false;
  xa.done = false;
  xa.ck_pos = -1;
  A.pos = 0;
  CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace q4m
