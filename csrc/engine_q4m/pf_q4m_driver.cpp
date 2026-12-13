// Q4: fast chunked prefill driver of the q4m engine (docs/qwen4_plan.md Q4). Uses the specialised kernels of pf_q4m_*.cu and the Q2
// elementwise ops that are already parallel (rms_gemma, router_topk, embed_streams, ple_lookup / gate / conv). Same state as the Q2
// reference path (GDN hist / S, KV caches, PLE history, pos_), so the two paths can be mixed per layer and decode continues from it.
// Every launch goes to the legacy default stream like the Q2 ops, so no cross-stream ordering is needed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/pf_q4m_ops.hpp"
#include "engine_q4m/spec_ctx.hpp"  // Q9: SlotX

namespace q4m {
namespace {
std::string lname(int L, const char* tail) {
  char b[64];
  std::snprintf(b, sizeof b, "L%02d.%s", L, tail);
  return b;
}
// PF4 (DGXI_PF_BM64 bitmask: 1 HC down, 2 HC mix, 4 small BF16 GEMMs (GDN b/a, QSA indexer, router), 8 shared expert, 16 out_proj, 32 in-proj, 64 PLE): CTA row tile 64 instead of the
// auto choice (128 once the grid has enough tiles); per-row results do not depend on BM
constexpr int PF_HC_BLOCK_MAX = 1024;
int pf_bm_site(int bit) {
  static const int m = std::getenv("DGXI_PF_BM64") ? std::atoi(std::getenv("DGXI_PF_BM64")) : 0;
  return (m & bit) ? 64 : 0;
}
PgSeg seg_of(const Linear& l, bf16* y, int ldy) {
  PgSeg sg;
  sg.w = l.w.as<uint8_t>();
  sg.sc = l.scale.ptr ? l.scale.as<uint8_t>() : nullptr;
  sg.rows = l.N;
  sg.wfmt = l.fmt == WFmt::BF16 ? PGW_BF16 : PGW_MXFP8;
  sg.y = y;
  sg.ldy = ldy;
  return sg;
}
int64_t pymod(int64_t a, int64_t m) {
  int64_t r = a % m;
  return r < 0 ? r + m : r;
}
}  // namespace

// ------------------------------------------------------------------------------------------------------------ buffers
struct Engine::PfImpl {
  Engine::PfOpts opts;
  int C = 0;
  DeviceBuffer slab;
  bf16 *X, *Xm, *xn, *xnb, *lowrank, *inj, *bi, *mix, *ba, *conv, *ql, *kl, *b4a, *b4b, *b4c, *iq, *blk, *rlog, *sgl, *y, *sd, *hsh, *mout, *rout;
  bf16 *ple_gvn, *ple_od;
  float *hc_part, *beta, *glog, *wts;
  uint8_t *biq, *bis, *oq, *os;
  int32_t *sel, *ids, *tok32;
  int64_t *tok, *ple_ids;
  int* nsparse;
  PfMoeBufs moe;
  // persistent per-engine state
  int max_seq = 0;
  DeviceBuffer rope;                     // f32 [max_seq][64]
  DeviceBuffer ple_nh;                   // bf16 [9][4H]
  std::map<int, DeviceBuffer> ck;        // per QSA layer: compressed keys bf16 [max_seq/4 + 1][128]
  std::map<int, int> ck_have;            // blocks of ck that are valid
  DeviceBuffer long_ws;                  // f32 [r_chunk][ld]
  LongSel lsel;
  // profiling
  struct Ev {
    std::string name;
    cudaEvent_t a, b;
  };
  std::vector<Ev> evs;
  std::map<std::string, double> times;
  bool tapping = false;
  std::map<int, std::vector<uint16_t>> tail;

  void assign(uint8_t* base, int rows) {
    size_t off = 0;
    auto take = [&](size_t n) {
      uint8_t* r = base ? base + off : nullptr;
      off += (n + 255) / 256 * 256;
      return r;
    };
    const size_t c = (size_t)rows, n = 8 * c;
    X = (bf16*)take(c * 8192 * 2);
    Xm = (bf16*)take(c * 8192 * 2);
    xn = (bf16*)take(c * 8192 * 2);
    xnb = (bf16*)take((size_t)PF_HC_BLOCK_MAX * 8192 * 2);  // PF3: the HC row-block buffer
    lowrank = (bf16*)take(c * 256 * 2);
    inj = (bf16*)take(c * 4 * 2);
    bi = (bf16*)take(c * 2048 * 2);
    hc_part = (float*)take(4 * c * 260 * 4);
    biq = take(c * 2048);
    bis = take(c * 64);
    mix = (bf16*)take(c * 12288 * 2);
    ba = (bf16*)take(c * 64 * 2);
    conv = (bf16*)take(c * 8192 * 2);
    ql = (bf16*)take(c * 2048 * 2);
    kl = (bf16*)take(c * 2048 * 2);
    glog = (float*)take(c * 32 * 4);
    beta = (float*)take(c * 32 * 4);
    b4a = (bf16*)take(c * 4096 * 2);
    b4b = (bf16*)take(c * 4096 * 2);
    b4c = (bf16*)take(c * 4096 * 2);
    oq = take(c * 4096);
    os = take(c * 128);
    iq = (bf16*)take(c * 512 * 2);
    blk = (bf16*)take(c * 2048 * 2);
    sel = (int32_t*)take(c * 2052 * 4);
    rlog = (bf16*)take(c * 256 * 2);
    sgl = (bf16*)take(c * 2 + 256);
    y = (bf16*)take(n * 2048 * 2);
    sd = (bf16*)take(c * 2048 * 2);
    hsh = (bf16*)take(c * 512 * 2);
    mout = (bf16*)take(c * 2048 * 2);
    rout = (bf16*)take(c * 2048 * 2);
    ids = (int32_t*)take(n * 4);
    wts = (float*)take(n * 4);
    moe.vals_in = (int32_t*)take(n * 4);
    moe.keys_out = (int32_t*)take(n * 4);
    moe.vals_out = (int32_t*)take(n * 4);
    moe.inv = (int32_t*)take(n * 4);
    moe.seg_off = (int32_t*)take((PF_NE + 1) * 4);
    moe.tile_e = (int32_t*)take((n / 64 + 512) * 4);
    moe.tile_r0 = (int32_t*)take((n / 64 + 512) * 4);
    moe.tile_rows = (int32_t*)take((n / 64 + 512) * 4);
    moe.ntiles = (int32_t*)take(4);
    moe.cub_tmp_bytes = pf_moe_route_tmp_bytes((int)n);
    moe.cub_tmp = take(moe.cub_tmp_bytes);
    moe.a4q = take(n * 1024);
    moe.a4s = take(n * 128);
    moe.h4q = take(n * 256);
    moe.h4s = take(n * 32);
    moe.y = y;
    tok = (int64_t*)take(c * 8);
    tok32 = (int32_t*)take(c * 4);
    ple_ids = (int64_t*)take(c * 16 * 8);
    nsparse = (int*)take(256);
    ple_gvn = (bf16*)take(c * 8192 * 2);
    ple_od = (bf16*)take(c * 8192 * 2);
    slab_bytes = off;
  }
  size_t slab_bytes = 0;
};

Engine::PfImpl& Engine::pf_ctx(int rows) {
  if (!pf_) {
    pf_ = std::make_shared<PfImpl>();
    pf_->max_seq = cfg_.max_seq;
    DeviceBuffer rope = DeviceBuffer::alloc((size_t)cfg_.max_seq * 64 * 4);
    pf_rope_table(cfg_.max_seq, rope.as<float>(), 0);
    pf_->rope = std::move(rope);
    pf_->ple_nh = DeviceBuffer::alloc((size_t)9 * H4 * 2);
    if (cfg_.max_seq > 16384) {  // long-context select workspace (qsa_select_long): f32 [r_chunk][ld]
      LongSel& l = pf_->lsel;
      l.max_nb = cfg_.max_seq / 4 + 1;
      l.ld = (l.max_nb + 3) / 4 * 4;
      const int r = (int)(((size_t)1 << 26) / (size_t)std::max(cfg_.max_seq, 1)) / 64 * 64;
      l.rows = std::min(8192, std::max(64, r));
      pf_->long_ws = DeviceBuffer::alloc((size_t)l.rows * l.ld * 4);
      l.score = pf_->long_ws.as<float>();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  PfImpl& P = *pf_;
  if (rows > P.C || !P.slab.ptr) {
    CUDA_CHECK(cudaDeviceSynchronize());
    P.slab = DeviceBuffer();
    P.C = 0;
    PfImpl tmp;
    tmp.assign(nullptr, rows);
    P.slab = DeviceBuffer::alloc(tmp.slab_bytes);
    CUDA_CHECK(cudaMemset(P.slab.ptr, 0, P.slab.bytes));
    P.assign(P.slab.as<uint8_t>(), rows);
    P.C = rows;
  }
  return P;
}

void Engine::pf_configure(const PfOpts& o) {
  if (!pf_) pf_ctx(64);
  pf_->opts = o;
  pf_moe_force_bm(o.moe_bm);
  pf_attn_set_psplit(o.attn_psplit);
}

std::map<std::string, double> Engine::pf_profile() {
  std::map<std::string, double> r;
  if (!pf_) return r;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& e : pf_->evs) {
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e.a, e.b));
    pf_->times[e.name] += ms;
    cudaEventDestroy(e.a);
    cudaEventDestroy(e.b);
  }
  pf_->evs.clear();
  r.swap(pf_->times);
  return r;
}

#define PF_SCOPE(NM_)                                                                                   \
  struct PfSc {                                                                                          \
    PfImpl* p;                                                                                           \
    PfImpl::Ev ev;                                                                                       \
    PfSc(PfImpl* pp, const char* n) : p(pp->opts.profile ? pp : nullptr) {                              \
      if (p) {                                                                                           \
        ev.name = n;                                                                                     \
        cudaEventCreate(&ev.a);                                                                          \
        cudaEventCreate(&ev.b);                                                                          \
        cudaEventRecord(ev.a, 0);                                                                        \
      }                                                                                                  \
    }                                                                                                    \
    ~PfSc() {                                                                                            \
      if (p) {                                                                                           \
        cudaEventRecord(ev.b, 0);                                                                        \
        p->evs.push_back(ev);                                                                            \
      }                                                                                                  \
    }                                                                                                    \
  } pf_sc_(pf_.get(), NM_)

// ------------------------------------------------------------------------------------------------------------- HC
// HC mix of X [T][8192]: xn, low rank (silu(down / 4)), inject logits, block_input bi (+ its MXFP8 bytes when `quant`).
void Engine::pf_hc(const HcW& hc, const bf16* X, int T, bool quant) {
  PfImpl& P = *pf_;
  PF_SCOPE("pf_hc");
  // PF3 (DGXI_PF_HC_BLOCK = rows, e.g. 512): the four HC kernels (rms, down GEMM + reduce, mix GEMM) run per block of rows through one small xn buffer (rows x 16 KiB), so that
  // xn, the split-K partials and the low-rank rows stay in the L2 between the kernels (the full-chunk passes write and re-read 3 x 66 MB per module at 4096 rows). Per-row results
  // are independent of the row count of a call (rms per (row, stream), GEMM k order fixed, split-K fixed), so the output is bitwise the same.
  static const int hcb = std::getenv("DGXI_PF_HC_BLOCK") ? std::atoi(std::getenv("DGXI_PF_HC_BLOCK")) : 0;
  const int RB = (hcb > 0 && !tap_ && P.xnb) ? std::min(std::max(hcb, 64) / 64 * 64, PF_HC_BLOCK_MAX) : T;
  for (int r0 = 0; r0 < T; r0 += RB) {
    const int n = std::min(RB, T - r0);
    bf16* xnb = RB < T ? P.xnb : P.xn;
    rms_gemma(X + (size_t)r0 * H4, n, S, H, H4, H, xnb, H4, H, nullptr, hc.norm_w.as<float>(), true, c_.eps);
    PgParams d;
    d.M = n;
    d.K = H4;
    d.a = xnb;
    d.lda = H4;
    d.seg[0] = seg_of(hc.down, P.lowrank + (size_t)r0 * LOWRANK, LOWRANK);
    d.seg[0].silu4 = 1;
    d.col0[1] = LOWRANK;
    d.nseg = 1;
    if (hc.inject.N) {
      d.seg[1] = seg_of(hc.inject, P.inj + (size_t)r0 * 4, 4);
      d.col0[2] = LOWRANK + 4;
      d.nseg = 2;
    }
    d.split_k = 4;
    d.part = P.hc_part;
    d.bm = pf_bm_site(1);
    pg_gemm(d, 0);
    PgParams u;
    u.M = n;
    u.K = LOWRANK;
    u.a = P.lowrank + (size_t)r0 * LOWRANK;
    u.lda = LOWRANK;
    u.seg[0] = seg_of(hc.up, nullptr, 0);
    u.nseg = 1;
    u.col0[1] = H4;
    u.epi = PGE_HCMIX;
    u.xn = xnb;
    u.bi = P.bi + (size_t)r0 * H;
    u.biq = quant ? P.biq + (size_t)r0 * H : nullptr;
    u.bis = quant ? P.bis + (size_t)r0 * 64 : nullptr;
    u.ldbis = 64;
    u.bm = pf_bm_site(2);
    pg_gemm(u, 0);
  }
}

// ------------------------------------------------------------------------------------------------------------- GDN
// Reads P.bi / P.biq / P.bis (the attention HC's block input); writes P.blk = bf16(out_proj) and Xm = bf16(X + blk * 2 sigmoid(inj / 4)).
void Engine::pf_gdn(int L, const LayerW& lw, int T, const bf16* X) {
  PfImpl& P = *pf_;
  const GdnW& g = lw.gdn;
  GdnState& st = gdn_.at(L);
  const std::string pfx = lname(L, "").substr(0, 3);
  {
    PF_SCOPE("pf_gdn_proj");
    PgParams p;
    p.M = T;
    p.K = H;
    p.afmt = PGA_E4M3;
    p.a = P.biq;
    p.lda = H;
    p.as = P.bis;
    p.ldas = 64;
    p.seg[0] = seg_of(g.qkv, P.mix, 12288);
    p.seg[1] = seg_of(g.z, P.mix + 8192, 12288);
    p.nseg = 2;
    p.col0[1] = 8192;
    p.col0[2] = 12288;
    p.bm = pf_bm_site(32);
    pg_gemm(p, 0);
    PgParams b;
    b.M = T;
    b.K = H;
    b.a = P.bi;
    b.lda = H;
    b.seg[0] = seg_of(g.b, P.ba, 64);
    b.seg[1] = seg_of(g.a, P.ba + 32, 64);
    b.nseg = 2;
    b.col0[1] = 32;
    b.col0[2] = 64;
    b.bm = pf_bm_site(4);
    pg_gemm(b, 0);
  }
  const bool tp = tap_;
  {
    PF_SCOPE("pf_gdn_core");
    pf_gdn_conv(P.mix, 12288, g.conv_w.as<bf16>(), st.hist.as<bf16>(), T, P.conv, 0);
    pf_gdn_prep(P.conv, P.ba, g.A_log.as<float>(), g.dt_bias.as<float>(), T, P.ql, P.kl, P.glog, P.beta, 0);
    pf_gdn_chunk(P.ql, P.kl, P.conv, P.glog, P.beta, st.S.as<float>(), T, P.opts.gdn_prec, P.b4a, 0);
    pf_gated_rmsnorm_mx(P.b4a, P.mix + 8192, 12288, g.norm_w.as<bf16>(), T, c_.eps, tp ? P.b4b : nullptr, P.oq, P.os, 128, 0);
  }
  if (tp) {
    CUDA_CHECK(cudaDeviceSynchronize());
    tap(pfx + ".gdn.conv_out", P.conv, "bf16", {T, GDN_C});
    tap(pfx + ".gdn.core_out_prenorm", P.b4a, "bf16", {T, 4096});
    tap(pfx + ".gdn.out_proj_in", P.b4b, "bf16", {T, 4096});
  }
  {
    PF_SCOPE("pf_gdn_out");
    PgParams p;
    p.M = T;
    p.K = 4096;
    p.afmt = PGA_E4M3;
    p.a = P.oq;
    p.lda = 4096;
    p.as = P.os;
    p.ldas = 128;
    p.epi = PGE_COMBINE;
    p.seg[0] = seg_of(g.out, P.blk, H);
    p.nseg = 1;
    p.col0[1] = H;
    p.Xres = X;
    p.inj = P.inj;
    p.Xout = P.Xm;
    p.bm = pf_bm_site(16);
    pg_gemm(p, 0);
  }
}

// ------------------------------------------------------------------------------------------------------------- QSA
void Engine::pf_qsa(int L, const LayerW& lw, int T, int pos0, const bf16* X) {
  PfImpl& P = *pf_;
  const QsaW& q = lw.qsa;
  AttnCache& c = kv_.at(L);
  if (c.len != pos0) throw std::runtime_error("q4m pf_qsa: KV length " + std::to_string(c.len) + " != pos0 " + std::to_string(pos0));
  if (pos0 + T > live_cap()) throw std::runtime_error("q4m pf_qsa: max_seq exceeded");
  vis_check_rows(pos0 + T);
  if (q.q.fmt != WFmt::MXFP8 || q.k.fmt != WFmt::MXFP8 || q.v.fmt != WFmt::MXFP8 || q.o.fmt != WFmt::MXFP8)
    throw std::runtime_error("q4m pf_qsa: expects MXFP8 q/k/v/o");
  const bool fp8 = kv_fp8_;
  const std::string pfx = lname(L, "").substr(0, 3);
  constexpr int LDM = 9856;  // q 8192 | k 512 | v 512 | indexer 640
  {
    PF_SCOPE("pf_qsa_proj");
    PgParams p;
    p.M = T;
    p.K = H;
    p.afmt = PGA_E4M3;
    p.a = P.biq;
    p.lda = H;
    p.as = P.bis;
    p.ldas = 64;
    p.seg[0] = seg_of(q.q, P.mix, LDM);
    p.seg[1] = seg_of(q.k, P.mix + 8192, LDM);
    p.seg[2] = seg_of(q.v, P.mix + 8704, LDM);
    p.nseg = 3;
    p.col0[1] = 8192;
    p.col0[2] = 8704;
    p.col0[3] = 9216;
    p.bm = pf_bm_site(32);
    pg_gemm(p, 0);
    PgParams ix;
    ix.M = T;
    ix.K = H;
    ix.a = P.bi;
    ix.lda = H;
    ix.seg[0] = seg_of(q.idx, P.mix + 9216, LDM);
    ix.nseg = 1;
    ix.col0[1] = 640;
    ix.bm = pf_bm_site(4);
    pg_gemm(ix, 0);
  }
  {
    PF_SCOPE("pf_qsa_prep");
    PfQsaPrep pp{};
    pp.qg = P.mix;
    pp.kk = P.mix + 8192;
    pp.vv = P.mix + 8704;
    pp.iqk = P.mix + 9216;
    pp.ldq = pp.ldk = pp.ldv = pp.ldi = LDM;
    pp.q_norm = q.q_norm.as<bf16>();
    pp.k_norm = q.k_norm.as<bf16>();
    pp.iq_norm = q.iq_norm.as<bf16>();
    pp.rope_cs = vis_rope_cs(P.rope.as<float>());  // phase V: the sequence's mRoPE table when the prompt has images
    pp.pos0 = pos0;
    pp.T = T;
    pp.eps = c_.eps;
    pp.fp8 = fp8;
    pp.kscale = q.k_scale;
    pp.vscale = q.v_scale;
    pp.kc = c.kc.ptr;
    pp.vc = c.vc.ptr;
    pp.rawc = c.raw.as<bf16>();
    pp.q = P.b4a;
    pp.gate = P.b4b;
    pp.iq = P.iq;
    pf_qsa_prepare(pp, 0);
    c.len = pos0 + T;
    // compressed indexer keys for the blocks that became complete (and any earlier ones this cache is missing)
    DeviceBuffer& ckb = P.ck[L];
    if (!ckb.ptr) ckb = DeviceBuffer::alloc((size_t)(live_cap() / 4 + 1) * 128 * 2);  // Q9: the bound slot's capacity
    int& have = P.ck_have[L];
    if (pos0 == 0) have = 0;
    const int nb_new = (pos0 + T) / 4;
    if (have > pos0 / 4) have = pos0 / 4;  // stale entries beyond the start of this chunk are recomputed
    pf_qsa_compress(c.raw.as<bf16>(), q.ik_norm.as<bf16>(), vis_rope_cs(P.rope.as<float>()), have, nb_new, c_.eps, ckb.as<bf16>(), 0);
    have = nb_new;
  }
  DeviceBuffer& ckb = P.ck[L];
  {
    PF_SCOPE("pf_qsa_select");
    CUDA_CHECK(cudaMemsetAsync(P.nsparse, 0, 4, 0));
    const bool lw_ok = cfg_.max_seq > 16384;
    pf_qsa_select_rows(P.iq, ckb.as<bf16>(), pos0, T, P.sel, P.nsparse, 0, lw_ok ? &P.lsel : nullptr, lw_ok ? P.opts.sel_min_nb : 4097);
  }
  {
    PF_SCOPE("pf_qsa_attn");
    pf_attn_prefill(P.b4a, P.b4b, c.kc.ptr, c.vc.ptr, P.sel, pos0, T, fp8, q.k_scale, q.v_scale, tap_ ? P.b4c : nullptr, P.oq, P.os, 128, 0);
  }
  if (tap_) {
    CUDA_CHECK(cudaDeviceSynchronize());
    tap(pfx + ".attn.q", P.b4a, "bf16", {T, NQ, HD});
    tap(pfx + ".attn.gate", P.b4b, "bf16", {T, NQ, HD});
    tap(pfx + ".attn.o_proj_in", P.b4c, "bf16", {T, NQ * HD});
  }
  {
    PF_SCOPE("pf_qsa_out");
    PgParams p;
    p.M = T;
    p.K = 4096;
    p.afmt = PGA_E4M3;
    p.a = P.oq;
    p.lda = 4096;
    p.as = P.os;
    p.ldas = 128;
    p.epi = PGE_COMBINE;
    p.seg[0] = seg_of(q.o, P.blk, H);
    p.nseg = 1;
    p.col0[1] = H;
    p.Xres = X;
    p.inj = P.inj;
    p.Xout = P.Xm;
    p.bm = pf_bm_site(16);
    pg_gemm(p, 0);
  }
}

// ------------------------------------------------------------------------------------------------------------- MoE
// Reads P.bi (the MLP HC block input). Xm / Xout null: outputs only (routed in P.rout, shared in P.sd, gate logit in P.sgl).
void Engine::pf_moe(int L, const LayerW& lw, int T, const bf16* Xm, bf16* Xout) {
  PfImpl& P = *pf_;
  const MoeW& m = lw.moe;
  const std::string pfx = lname(L, "").substr(0, 3);
  const int n = T * PF_TOPK;
  {
    PF_SCOPE("pf_moe_router");
    PgParams p;
    p.M = T;
    p.K = H;
    p.a = P.bi;
    p.lda = H;
    p.seg[0] = seg_of(m.router, P.rlog, NE);
    p.seg[1] = seg_of(m.shared_gate, P.sgl, 1);
    p.nseg = 2;
    p.col0[1] = NE;
    p.col0[2] = NE + 1;
    p.bm = pf_bm_site(4);
    pg_gemm(p, 0);
    router_topk(P.rlog, T, P.ids, P.wts);
  }
  if (tap_) {
    CUDA_CHECK(cudaDeviceSynchronize());
    tap(pfx + ".router_logits", P.rlog, "bf16", {T, NE});
    tap(pfx + ".router_topk_ids", P.ids, "i32", {T, TOPK});
    tap(pfx + ".router_topk_weights", P.wts, "f32", {T, TOPK});
  }
  {
    PF_SCOPE("pf_moe_route");
    pf_moe_route(P.ids, n, P.moe, 0);
    pf_moe_quant_a4(P.bi, P.ids, m.in_scale.as<float>(), T, P.moe, 0);
  }
  {
    PF_SCOPE("pf_moe_experts");
    PfMoeW mw{m.w13.as<uint8_t>(), m.s13.as<uint8_t>(), m.w2.as<uint8_t>(), m.s2.as<uint8_t>(), m.ws2.as<float>(), m.in_scale.as<float>()};
    pg_moe_gemm_w13(mw, P.moe, n, 0, 2, 0);
    pg_moe_gemm_w2(mw, P.moe, n, 0);
  }
  {
    PF_SCOPE("pf_moe_shared");
    PgParams p;
    p.M = T;
    p.K = H;
    p.a = P.bi;
    p.lda = H;
    p.epi = PGE_SWIGLU_BF;
    p.seg[0] = seg_of(m.sh_gate, nullptr, 0);
    p.seg[1] = seg_of(m.sh_up, nullptr, 0);
    p.nseg = 2;
    p.col0[1] = INTER;
    p.col0[2] = 2 * INTER;
    p.hbf = P.hsh;
    p.ldhbf = INTER;
    p.bm = pf_bm_site(8);
    pg_gemm(p, 0);
    PgParams d;
    d.M = T;
    d.K = INTER;
    d.a = P.hsh;
    d.lda = INTER;
    d.seg[0] = seg_of(m.sh_down, P.sd, H);
    d.nseg = 1;
    d.col0[1] = H;
    d.bm = pf_bm_site(8);
    pg_gemm(d, 0);
  }
  {
    PF_SCOPE("pf_moe_final");
    PfFinalize f{};
    f.y = P.y;
    f.wts = P.wts;
    f.ids = P.ids;
    f.sd = P.sd;
    f.sgl = P.sgl;
    f.Xm = Xm;
    f.inj = P.inj;
    f.Xout = Xout;
    f.moe_out = tap_ && Xout ? P.mout : nullptr;
    f.routed_out = (tap_ || !Xout) ? P.rout : nullptr;
    pf_moe_finalize(f, T, 0);
  }
  if (tap_) {
    CUDA_CHECK(cudaDeviceSynchronize());
    tap(pfx + ".moe.routed", P.rout, "bf16", {T, H});
    tap(pfx + ".moe.shared_raw", P.sd, "bf16", {T, H});
    tap(pfx + ".moe.shared_gate_logit", P.sgl, "bf16", {T, 1});
    if (Xout) tap(pfx + ".moe.out", P.mout, "bf16", {T, H});
  }
}

// ------------------------------------------------------------------------------------------------------------- PLE
void Engine::pf_ple(bf16* X, int T, const std::vector<int64_t>& ids) {
  PfImpl& P = *pf_;
  const PleW& p = w_.ple;
  if (!p.loaded) throw std::runtime_error("PLE not loaded");
  PF_SCOPE("pf_ple");
  // hashed row ids on the host (segment reset at EOS; context = the last two tokens of the previous chunk), as Engine::ple
  const int n = T + 2;
  std::vector<int64_t> full(n), seg(n);
  full[0] = ple_ctx_[0];
  full[1] = ple_ctx_[1];
  for (int i = 0; i < T; ++i) full[2 + i] = ids[i];
  int64_t last = -1;
  for (int i = 0; i < n; ++i) {
    seg[i] = last + 1;
    if (full[i] == c_.eos) last = i;
  }
  std::vector<int64_t> gid((size_t)T * 16);
  for (int i = 2; i < n; ++i) {
    int64_t sh[3];
    for (int s = 0; s < 3; ++s) sh[s] = (i - s >= 0 && (i - seg[i]) >= s) ? full[i - s] : c_.eos;
    for (int ng = 2; ng <= 3; ++ng) {
      uint64_t mixed = (uint64_t)sh[0] * (uint64_t)p.mult[0];
      for (int j = 1; j < ng; ++j) mixed ^= (uint64_t)sh[j] * (uint64_t)p.mult[j];
      for (int j = 0; j < 8; ++j) {
        const int hd = (ng - 2) * 8 + j;
        gid[(size_t)(i - 2) * 16 + hd] = pymod((int64_t)mixed, p.sizes[hd]) + p.offsets[hd];
      }
    }
  }
  ple_ctx_[0] = full[n - 2];
  ple_ctx_[1] = full[n - 1];
  CUDA_CHECK(cudaMemcpy(P.ple_ids, gid.data(), gid.size() * 8, cudaMemcpyHostToDevice));
  if (tap_) {
    tap("ple.in", X, "bf16", {T, H4});
    tap("ple.ids", P.ple_ids, "i64", {T, 16});
  }
  if (ple_) ple_pf_lookup(gid, P.ple_ids, T, P.bi);  // PLE offload: rows staged from the sidecar (read ahead by prefill())
  else ple_lookup(p.rows.as<uint8_t>(), P.ple_ids, T * 16, p.scale, P.bi);  // rows [T][16 x 128] = [T][2048]
  if (tap_) tap("ple.ngram_embedding", P.bi, "bf16", {T, H});
  PgParams g;
  g.M = T;
  g.K = H;
  g.a = P.bi;
  g.lda = H;
  g.seg[0] = seg_of(p.key, P.mix, H4);        // key [T][8192]
  g.seg[1] = seg_of(p.value, P.blk, H);       // value [T][2048]
  g.nseg = 2;
  g.col0[1] = H4;
  g.col0[2] = H4 + H;
  g.bm = pf_bm_site(64);
  pg_gemm(g, 0);
  if (tap_) tap_kv("ple.kv_proj", P.mix, P.blk, T);
  rms_gemma(P.mix, T, S, H, H4, H, P.xn, H4, H, nullptr, p.norm_key.as<float>(), true, c_.eps);       // key_n
  rms_gemma(X, T, S, H, H4, H, P.conv, H4, H, nullptr, p.norm_query.as<float>(), true, c_.eps);       // q_n
  ple_gate(P.xn, P.conv, P.blk, T, P.Xm);                                                              // gv
  rms_gemma(P.Xm, T, S, H, H4, H, P.ple_gvn, H4, H, nullptr, p.norm_conv.as<float>(), true, c_.eps);  // gvn
  ple_conv(P.Xm, P.ple_gvn, ple_hist_.as<bf16>(), p.conv_w.as<bf16>(), X, T, P.ple_od, X, P.ple_nh.as<bf16>());
  CUDA_CHECK(cudaMemcpy(ple_hist_.ptr, P.ple_nh.ptr, ple_hist_.bytes, cudaMemcpyDeviceToDevice));
  if (tap_) {
    tap("ple.out_delta", P.ple_od, "bf16", {T, H4});
    tap("ple.out", X, "bf16", {T, H4});
  }
}

// ----------------------------------------------------------------------------------------------------------- layer
void Engine::pf_layer(int L, bf16* X, int T, int pos0) {
  PfImpl& P = *pf_;
  const LayerW& lw = lw_of(L);
  if (!lw.loaded) throw std::runtime_error("layer " + std::to_string(L) + " not loaded");
  const std::string pre = lname(L, "");
  const std::string pfx = pre.substr(0, 3);
  if (tap_) tap(pre + "attn_hc.state_in", X, "bf16", {T, H4});
  pf_hc(lw.attn_hc, X, T, true);
  if (df_ptap_) df_prefill_tap(L, P.bi, T, pos0);  // S2 (DFlash2): the attention-side block input of the tap layers into the drafter's tap ring (null-by-default hook)
  if (tap_) {
    CUDA_CHECK(cudaDeviceSynchronize());
    tap(pre + "attn_hc.xn", P.xn, "bf16", {T, H4});
    tap(pre + "attn_hc.lowrank", P.lowrank, "bf16", {T, LOWRANK});
    tap(pre + "attn_hc.block_input", P.bi, "bf16", {T, H});
    tap(pre + "attn_hc.inj_logits", P.inj, "bf16", {T, S});
  }
  if (lw.is_attn) pf_qsa(L, lw, T, pos0, X);
  else pf_gdn(L, lw, T, X);
  if (tap_) {
    CUDA_CHECK(cudaDeviceSynchronize());
    tap(pre + "attn.out", P.blk, "bf16", {T, H});
    tap(pre + "mlp_hc.state_in", P.Xm, "bf16", {T, H4});
  }
  pf_hc(lw.mlp_hc, P.Xm, T, false);
  if (tap_) {
    CUDA_CHECK(cudaDeviceSynchronize());
    tap(pre + "mlp_hc.xn", P.xn, "bf16", {T, H4});
    tap(pre + "mlp_hc.lowrank", P.lowrank, "bf16", {T, LOWRANK});
    tap(pre + "mlp_hc.block_input", P.bi, "bf16", {T, H});
    tap(pre + "mlp_hc.inj_logits", P.inj, "bf16", {T, S});
  }
  pf_moe(L, lw, T, P.Xm, X);
  if (tap_) {
    CUDA_CHECK(cudaDeviceSynchronize());
    tap(pre + "post_state", X, "bf16", {T, H4});
  }
  if (P.opts.tail_rows > 0) {
    const int r = std::min(T, P.opts.tail_rows);
    std::vector<uint16_t>& v = P.tail[L];
    v.resize((size_t)r * H4);
    CUDA_CHECK(cudaMemcpy(v.data(), X + (size_t)(T - r) * H4, v.size() * 2, cudaMemcpyDeviceToHost));
  }
}

std::map<int, std::vector<uint16_t>> Engine::pf_tail() {
  std::map<int, std::vector<uint16_t>> r;
  if (pf_) r.swap(pf_->tail);
  return r;
}

// --------------------------------------------------------------------------------------------------- entry points
void Engine::prefill(const std::vector<int64_t>& ids, int start, int chunk, int tail, std::vector<uint16_t>& hidden, std::vector<uint16_t>& X4) {
  const int T = (int)ids.size();
  const int sp = start < 0 ? pos_ : start;
  if (T <= 0) throw std::runtime_error("prefill: no tokens");
  if (sp + T > live_cap()) throw std::runtime_error("prefill: max_seq exceeded (" + std::to_string(sp + T) + " > " + std::to_string(live_cap()) + ")");
  const int CH = chunk > 0 ? std::min(chunk, T) : std::min(8192, T);
  PfImpl& P = pf_ctx(CH);
  for (int L = 0; L < c_.n_layers; ++L)
    if (!w_.layers[L].loaded) throw std::runtime_error("prefill: all layers must be loaded");
  if (!w_.ple.loaded) throw std::runtime_error("prefill: PLE must be loaded");
  // Taps (set_tap) copy every layer's tensors to the host; they are meaningful for a single chunk (a later chunk overwrites them).
  if (ple_) ple_clear_err();  // PLE offload (review F5): a flag left by an earlier failed request must not fail this one
  int last_n = 0;
  for (int c0 = 0; c0 < T; c0 += CH) {
    const int n = std::min(CH, T - c0);
    std::vector<int64_t> sub(ids.begin() + c0, ids.begin() + c0 + n);
    pf_chunk_begin(ids, (size_t)c0, n, CH);
    vis_inject(P.X, sp + c0, n, 0);  // phase V (no-op for text)
    int L = 0;
    pf_chunk_layers(sub, sp + c0, n, L, c_.n_layers);
    last_n = n;
  }
  pf_chunk_tail(last_n, tail, hidden, X4);
  pos_ = sp + T;
}

// ---- Q9b: the chunk loop of prefill() in pieces (Engine::pf_step_begin / pf_step_layers / pf_step_end)
void Engine::pf_chunk_begin(const std::vector<int64_t>& ids, size_t c0, int n, int CH) {
  PfImpl& P = pf_ctx(CH);
  std::vector<int64_t> sub(ids.begin() + c0, ids.begin() + c0 + n);
  if (ple_) ple_pf_chunk_begin(ids, c0, n, CH);  // PLE offload: this chunk's reads start, the next chunk is staged while this one computes
  CUDA_CHECK(cudaMemcpy(P.tok, sub.data(), (size_t)n * 8, cudaMemcpyHostToDevice));
  embed_streams(w_.embed.as<bf16>(), P.tok, n, P.X);
}

bool Engine::pf_chunk_layers(const std::vector<int64_t>& sub, int pos0, int n, int& L, int k) {
  PfImpl& P = *pf_;
  const int L1 = k >= c_.n_layers - L ? c_.n_layers : L + k;
  for (; L < L1; ++L) {
    if ((P.opts.slow_mask >> L) & 1) {  // Q4-LC bisect: this layer on the Q2 reference path (it runs PLE itself), same state
      layer_dev(L, P.X, n, sub, pos0);
      continue;
    }
    if (L == c_.ple_layer) pf_ple(P.X, n, sub);
    pf_layer(L, P.X, n, pos0);
  }
  return L >= c_.n_layers;
}

void Engine::pf_chunk_tail(int last_n, int tail, std::vector<uint16_t>& hidden, std::vector<uint16_t>& X4) {
  PfImpl& P = *pf_;
  CUDA_CHECK(cudaDeviceSynchronize());
  if (ple_) ple_check_pf();  // PLE offload (review F1; review 2 C4: the prefill's own flag word): no state (hidden rows, snapshot, cache entry) leaves a prefill with an unchecked staged row
  const int tr = std::max(1, std::min(tail, last_n));
  arena_.off = 0;
  const bf16* Xt = P.X + (size_t)(last_n - tr) * H4;
  bf16* blk = mixer_out(w_.final_hc, Xt, tr, "final");
  tap("final.state", Xt, "bf16", {tr, H4});
  tap("final.mixer_out", blk, "bf16", {tr, H});
  hidden.resize((size_t)tr * H);
  X4.resize((size_t)tr * H4);
  CUDA_CHECK(cudaMemcpy(hidden.data(), blk, hidden.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(X4.data(), Xt, X4.size() * 2, cudaMemcpyDeviceToHost));
}

std::vector<uint16_t> Engine::layer_fast(int L, const std::vector<uint16_t>& Xh, const std::vector<int64_t>& ids, int pos0) {
  const int T = (int)(Xh.size() / H4);
  PfImpl& P = pf_ctx(std::max(T, 64));
  CUDA_CHECK(cudaMemcpy(P.X, Xh.data(), Xh.size() * 2, cudaMemcpyHostToDevice));
  arena_.off = 0;
  if (L == c_.ple_layer) pf_ple(P.X, T, ids);
  pf_layer(L, P.X, T, pos0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> r(Xh.size());
  CUDA_CHECK(cudaMemcpy(r.data(), P.X, r.size() * 2, cudaMemcpyDeviceToHost));
  return r;
}

void Engine::moe_fast(int L, const std::vector<uint16_t>& xh, int T, std::vector<uint16_t>& routed, std::vector<uint16_t>& shared, std::vector<uint16_t>& gl) {
  PfImpl& P = pf_ctx(std::max(T, 64));
  CUDA_CHECK(cudaMemcpy(P.bi, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
  const LayerW& lw = lw_of(L);
  if (L == c_.n_layers) throw std::runtime_error("moe_fast: the MTP layer is not supported (BF16 experts)");
  pf_moe(L, lw, T, nullptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  routed.resize((size_t)T * H);
  shared.resize((size_t)T * H);
  gl.resize(T);
  CUDA_CHECK(cudaMemcpy(routed.data(), P.rout, routed.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(shared.data(), P.sd, shared.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(gl.data(), P.sgl, gl.size() * 2, cudaMemcpyDeviceToHost));
}

// ---- Q8 (pf_q4m_mtp.cpp): read access to the latest chunk's pre-mixer state and the rope table, for the fast drafter prefill
Engine::PfHandle Engine::pf_handle() {
  if (!pf_) throw std::runtime_error("pf_handle: no prefill context");
  return PfHandle{pf_->X, vis_rope_cs(pf_->rope.as<float>())};  // phase V: the drafter rows use the sequence's positions too
}

// ---- Q8 (prefix cache): after a snapshot restore the compressed-key cache of the prefill may hold another conversation's blocks; forget them so that the
// next chunk rebuilds [0, rows / 4) from the (restored) raw keys, exactly as a cold prefill computed them.
void Engine::pf_ck_reset() {
  if (pf_)
    for (auto& kv : pf_->ck_have) kv.second = 0;
}

// ---- Q9 (concurrency, slots.cpp): the prefill's compressed keys belong to a sequence; slot_swap exchanges them with the parked slot's
void Engine::pf_slot_swap(SlotX& x) {
  pf_->ck.swap(x.pf_ck);
  pf_->ck_have.swap(x.pf_ck_have);
}

}  // namespace q4m
