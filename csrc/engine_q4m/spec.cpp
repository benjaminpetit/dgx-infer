// Q5 speculative decoding driver (docs/qwen4_plan.md Q5): the verify pass (T = 2..8 rows through the multi-row kernels of spec_*.cu, bitwise the T = 1
// fast step per row), the BF16 MTP drafter (catch-up rows inside the verify graph + a chain graph of single-row steps with confidence gating), the cycle
// loop with ONE host synchronisation per cycle, the policy (fixed K / auto-K, prefix-confidence gating) and the test seams.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_ctx.hpp"
#include "engine_q4m/spec.hpp"

namespace q4m {
namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

constexpr int NGDN = 30;
constexpr int AMS = 4096;  // argmax partials per row
// auto-K cost model (ms), measured on the box (docs/qwen4_results.md Q5): cycle(K) = kCycBase + K * (kRowMs + kChainMs + lm_head(draft vocab))
constexpr double kCycBase = 18.5, kRowMs = 3.6, kChainMs = 0.8;

// per-stage GPU timing (spec_profile): eager launches with an event after each stage; off in normal runs
bool g_prof = false;
cudaStream_t g_ps = nullptr;
std::vector<std::pair<const char*, cudaEvent_t>> g_pev;
void prof_mark(const char* t) {
  cudaEvent_t e;
  cudaEventCreate(&e);
  cudaEventRecord(e, g_ps);
  g_pev.push_back({t, e});
}
#define PROF(tag)                \
  do {                           \
    if (g_prof) prof_mark(tag);  \
  } while (0)

struct RowBufs {
  bf16 *Xm, *X0;
  float *part, *rr;
  bf16 *bi, *inj_a, *inj_m;
  bf16 *z, *ba, *core, *attn_out;                 // GDN scratch (main model; `ba` of the verify is per layer in SpecCtx)
  bf16 *qg, *kk, *vv, *iq, *qn, *gate, *iqq, *ao;
  int32_t* sel;
  float* attn_part;
  bf16* rlog;
  int32_t* ids;
  float* wts;
  int32_t* u_exp;
  uint32_t* u_mask;
  int8_t* u_slot;
  int32_t* n_u;
  float* hq;
  bf16* hd;
  bf16 *ple_rows, *ple_key, *ple_val, *gv, *gvn;  // PLE rows (main)
  bf16 *e1, *h1, *ee, *hh;                        // drafter pre-stage
};

RSeg rseg(const Linear& l, uint8_t epi, bf16* y, int ystride) {
  RSeg g{};
  g.w = static_cast<const uint8_t*>(l.w.ptr);
  g.sc = static_cast<const uint8_t*>(l.scale.ptr);
  g.rows = l.N;
  g.fmt = l.fmt == WFmt::MXFP8 ? GFMT_MXFP8 : GFMT_BF16;
  g.aq = l.fmt == WFmt::MXFP8 ? 1 : 0;
  g.epi = epi;
  g.y = y;
  g.ystride = ystride;
  return g;
}
void rfinish(RGemvParams& p) {
  p.row0[0] = 0;
  for (int i = 0; i < p.nseg; ++i) p.row0[i + 1] = p.row0[i] + p.seg[i].rows;
}
}  // namespace

struct Engine::SpecCtx {
  DeviceBuffer pool;
  size_t off = 0;
  template <class T>
  T* take(size_t n) {
    const size_t a = (n * sizeof(T) + 255) & ~size_t(255);
    if (off + a > pool.bytes) throw std::runtime_error("q4m spec pool exhausted");
    T* p = reinterpret_cast<T*>(static_cast<char*>(pool.ptr) + off);
    off += a;
    return p;
  }
  SpecDev* dev = nullptr;
  SpecDev* host = nullptr;  // pinned
  int32_t* pcfg = nullptr;  // pinned {tau bits, force_c}
  FastCtl *ctl = nullptr, *mctl = nullptr, *mctl1 = nullptr;
  int32_t *vtok = nullptr, *am_tok = nullptr;
  bf16 *XA = nullptr, *XB = nullptr, *XF = nullptr;
  float *am_val = nullptr;
  int* am_idx = nullptr;
  bf16* logits = nullptr;  // [8][V] verify logits
  bf16 *mx2 = nullptr, *mrows = nullptr, *hrow = nullptr, *mlogits = nullptr;
  bf16 *g_qkv = nullptr, *g_conv = nullptr, *g_ba = nullptr;
  RowBufs rb{}, mb{};
  std::map<int, DeviceBuffer> S2;
  std::vector<int> gi;  // layer -> GDN index
  DeviceBuffer mck;     // MTP compressed keys
  std::map<int, cudaGraphExec_t> graphs;
  bool gpdl = false, gfp8 = false;
  int nd = VOCAB, gnd = VOCAB;  // draft vocabulary (rows of the lm_head the drafter scores)
  Engine::SpecOpts o;
  bool active = false, done = false;
  int T_next = 2, K_next = 3;
  SpecDev last{};  // host copy after the previous sync
  // statistics
  double ms_cycles = 0, ms_begin = 0;
  int64_t n_cycles = 0, n_tokens = 0;
  int64_t n_rows = 0;
  double alpha_num[8] = {0}, alpha_den[8] = {0};
  bool warmed = false;
  // sampling (Phase 6d port)
  SampDev* samp = nullptr;
  int32_t* counts = nullptr;
  uint32_t* pbits = nullptr;
  float* scr = nullptr;
  float* sout = nullptr;  // pacc f32 [8] @0, res i32 [8] @8, full i32 [8] @16
  bool sampling = false;  // the cycles of the current generation sample
  bool samp_ready = false;
};

void Engine::spec_alloc() {
  if (spec_) return;
  if (!w_.mtp.loaded) throw std::runtime_error("q4m spec: the MTP layer is not loaded");
  fast_alloc();
  auto sp = std::make_shared<SpecCtx>();
  SpecCtx& S = *sp;
  S.pool = DeviceBuffer::alloc((size_t)200 << 20);
  S.dev = S.take<SpecDev>(1);
  S.ctl = S.take<FastCtl>(TMAX);
  S.mctl = S.take<FastCtl>(TMAX);
  S.mctl1 = S.take<FastCtl>(1);
  S.vtok = S.take<int32_t>(TMAX);
  S.am_tok = S.take<int32_t>(TMAX);
  S.XA = S.take<bf16>((size_t)TMAX * H4);
  S.XB = S.take<bf16>((size_t)TMAX * H4);
  S.XF = S.take<bf16>((size_t)TMAX * H4);
  S.am_val = S.take<float>((size_t)TMAX * AMS);
  S.am_idx = S.take<int>((size_t)TMAX * AMS);
  S.logits = S.take<bf16>((size_t)TMAX * VOCAB);
  S.mx2 = S.take<bf16>(H4);
  S.mrows = S.take<bf16>((size_t)TMAX * H4);
  S.hrow = S.take<bf16>(H);
  S.mlogits = S.take<bf16>(VOCAB);
  S.samp = S.take<SampDev>(1);
  S.counts = S.take<int32_t>(VOCAB);
  S.pbits = S.take<uint32_t>(VOCAB / 32 + 2);
  S.scr = S.take<float>((size_t)TMAX * VOCAB);
  S.sout = S.take<float>(64);
  int ngdn = 0;
  S.gi.assign(c_.n_layers, -1);
  for (int L = 0; L < c_.n_layers; ++L)
    if (!w_.layers[L].is_attn) S.gi[L] = ngdn++;
  if (ngdn != NGDN) throw std::runtime_error("q4m spec: expected 30 GDN layers");
  S.g_qkv = S.take<bf16>((size_t)NGDN * TMAX * 8192);
  S.g_conv = S.take<bf16>((size_t)NGDN * TMAX * 8192);
  S.g_ba = S.take<bf16>((size_t)NGDN * TMAX * 64);
  auto mk = [&](RowBufs& B, bool main) {
    B.Xm = S.take<bf16>((size_t)TMAX * H4);
    B.X0 = S.take<bf16>((size_t)TMAX * H4);
    B.part = S.take<float>((size_t)TMAX * 4 * (LOWRANK + 4));
    B.rr = S.take<float>((size_t)TMAX * 4);
    B.bi = S.take<bf16>((size_t)TMAX * H);
    B.inj_a = S.take<bf16>((size_t)TMAX * 8);
    B.inj_m = S.take<bf16>((size_t)TMAX * 8);
    B.z = S.take<bf16>((size_t)TMAX * 4096);
    B.ba = S.take<bf16>((size_t)TMAX * 64);
    B.core = S.take<bf16>((size_t)TMAX * 4096);
    B.attn_out = S.take<bf16>((size_t)TMAX * H);
    B.qg = S.take<bf16>((size_t)TMAX * NQ * HD * 2);
    B.kk = S.take<bf16>((size_t)TMAX * NKV * HD);
    B.vv = S.take<bf16>((size_t)TMAX * NKV * HD);
    B.iq = S.take<bf16>((size_t)TMAX * (IDX_H + 1) * IDX_D);
    B.qn = S.take<bf16>((size_t)TMAX * NQ * HD);
    B.gate = S.take<bf16>((size_t)TMAX * NQ * HD);
    B.iqq = S.take<bf16>((size_t)TMAX * IDX_H * IDX_D);
    B.ao = S.take<bf16>((size_t)TMAX * NQ * HD);
    B.sel = S.take<int32_t>(2052);
    B.attn_part = S.take<float>(ATTN_PART_ROW);
    B.rlog = S.take<bf16>((size_t)TMAX * 264);
    B.ids = S.take<int32_t>((size_t)TMAX * 8);
    B.wts = S.take<float>((size_t)TMAX * 8);
    B.u_exp = S.take<int32_t>(64);
    B.u_mask = S.take<uint32_t>(64);
    B.u_slot = S.take<int8_t>(64 * 8);
    B.n_u = S.take<int32_t>(4);
    B.hq = S.take<float>((size_t)TMAX * 9 * INTER);
    B.hd = S.take<bf16>((size_t)TMAX * 9 * INTER);
    if (main) {
      B.ple_rows = S.take<bf16>((size_t)TMAX * H);
      B.ple_key = S.take<bf16>((size_t)TMAX * H4);
      B.ple_val = S.take<bf16>((size_t)TMAX * H);
      B.gv = S.take<bf16>((size_t)TMAX * H4);
      B.gvn = S.take<bf16>((size_t)TMAX * H4);
    } else {
      B.e1 = S.take<bf16>((size_t)TMAX * H);
      B.ee = S.take<bf16>((size_t)TMAX * H);
      B.h1 = S.take<bf16>((size_t)TMAX * H4);
      B.hh = S.take<bf16>((size_t)TMAX * H4);
    }
  };
  mk(S.rb, true);
  mk(S.mb, false);
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&S.host), sizeof(SpecDev), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&S.pcfg), 16, cudaHostAllocDefault));
  for (int L = 0; L < c_.n_layers; ++L)
    if (!w_.layers[L].is_attn) S.S2[L] = DeviceBuffer::alloc((size_t)GDN_NV * 128 * 128 * 4);
  S.mck = DeviceBuffer::alloc((size_t)(cfg_.max_seq / IDX_G + 1) * IDX_D * 2);
  rgemv_warm();
  rmoe_warm();
  spec_ = sp;
}

// ----------------------------------------------------------------------------------------------------------------- launch sequences
void Engine::spec_launch_ple_rows(int T, bf16* X) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  RowBufs& B = S.rb;
  const PleW& p = w_.ple;
  cudaStream_t s = f.s;
  for (int t = 0; t < T; ++t) {
    PleArgs pa{S.ctl + t, p.rows.as<uint8_t>(), p.scale, f.ple_mult.as<int64_t>(), f.ple_sizes.as<int64_t>(), f.ple_off.as<int64_t>(), c_.eos,
               B.ple_rows + (size_t)t * H, nullptr};
    ple_lookup_dev(pa, s);
  }
  RGemvParams g{};
  g.T = T;
  g.K = 2048;
  g.x = B.ple_rows;
  g.xstride = 2048;
  g.nseg = 2;
  g.seg[0] = rseg(p.key, EPI_STORE, B.ple_key, H4);
  g.seg[1] = rseg(p.value, EPI_STORE, B.ple_val, H);
  rfinish(g);
  rgemv(g, s);
  RPleArgs pm{};
  pm.T = T;
  pm.X = X;
  pm.key = B.ple_key;
  pm.value = B.ple_val;
  pm.norm_key = p.norm_key.as<float>();
  pm.norm_query = p.norm_query.as<float>();
  pm.norm_conv = p.norm_conv.as<float>();
  pm.conv_w = p.conv_w.as<bf16>();
  pm.hist = ple_hist_.as<bf16>();
  pm.gv = B.gv;
  pm.gvn = B.gvn;
  pm.eps = c_.eps;
  rple_gate(pm, s);
  rple_conv(pm, s);
}

void Engine::spec_launch_layer_rows(int T, int L, const bf16* Xin, bf16* Xout, const FastCtl* ctl, bool mtp, const int32_t* act) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  RowBufs& B = mtp ? S.mb : S.rb;
  const LayerW& lw = mtp ? w_.mtp.layer : w_.layers[L];
  cudaStream_t s = f.s;
  auto base = [&]() {
    RGemvParams p{};
    p.T = T;
    p.active = act;
    return p;
  };
  RHcArgs hc{};
  hc.T = T;
  hc.X = Xin;
  hc.norm_w = lw.attn_hc.norm_w.as<float>();
  hc.eps = c_.eps;
  hc.down = lw.attn_hc.down.w.as<bf16>();
  hc.inject = lw.attn_hc.inject.w.as<bf16>();
  hc.up = lw.attn_hc.up.w.as<bf16>();
  hc.part = B.part;
  hc.rr = B.rr;
  hc.bi = B.bi;
  hc.inj = B.inj_a;
  rhc_down(hc, s);
  rhc_up_mix(hc, s);
  PROF("hc_attn");

  if (!mtp && !lw.is_attn) {
    const GdnW& g = lw.gdn;
    GdnState& st = gdn_.at(L);
    const int gi = S.gi[L];
    bf16* qkv = S.g_qkv + (size_t)gi * TMAX * 8192;
    bf16* cv = S.g_conv + (size_t)gi * TMAX * 8192;
    bf16* ba = S.g_ba + (size_t)gi * TMAX * 64;
    RGemvParams p = base();
    p.K = 2048;
    p.x = B.bi;
    p.xstride = 2048;
    p.nseg = 4;
    p.seg[0] = rseg(g.qkv, EPI_STORE, qkv, 8192);
    p.seg[1] = rseg(g.z, EPI_STORE, B.z, 4096);
    p.seg[2] = rseg(g.b, EPI_STORE, ba, 64);
    p.seg[3] = rseg(g.a, EPI_STORE, ba + 32, 64);
    rfinish(p);
    rgemv(p, s);
  PROF("gdn_gemv");
    RConvArgs ca{T, qkv, st.hist.as<bf16>(), g.conv_w.as<bf16>(), cv};
    rgdn_conv(ca, s);
  PROF("gdn_conv");
    RGdnArgs ga{};
    ga.T = T;
    ga.conv_out = cv;
    ga.ba = ba;
    ga.A_log = g.A_log.as<float>();
    ga.dt_bias = g.dt_bias.as<float>();
    ga.Sa = st.S.as<float>();
    ga.Sb = S.S2.at(L).as<float>();
    ga.par = &S.dev->par;
    ga.nrow = nullptr;
    ga.core = B.core;
    rgdn_rec(ga, s);
  PROF("gdn_rec");
    RGemvParams o = base();
    o.K = 4096;
    o.x = B.core;
    o.xstride = 4096;
    o.pro = PRO_GDNNORM;
    o.z = B.z;
    o.gnorm_w = g.norm_w.as<bf16>();
    o.eps = c_.eps;
    o.nseg = 1;
    o.seg[0] = rseg(g.out, EPI_COMBINE, B.attn_out, H);
    rfinish(o);
    o.Xres = Xin;
    o.inj = B.inj_a;
    o.Xout = B.Xm;
    rgemv(o, s);
  PROF("gdn_out");
  } else {
    const QsaW& q = lw.qsa;
    AttnCache& c = kv_.at(mtp ? c_.n_layers : L);
    bf16* ck = mtp ? S.mck.as<bf16>() : f.ck.at(L).as<bf16>();
    const bool fp8 = kv_fp8_;
    RGemvParams p = base();
    p.K = 2048;
    p.x = B.bi;
    p.xstride = 2048;
    p.nseg = 4;
    p.seg[0] = rseg(q.q, EPI_STORE, B.qg, NQ * HD * 2);
    p.seg[1] = rseg(q.k, EPI_STORE, B.kk, NKV * HD);
    p.seg[2] = rseg(q.v, EPI_STORE, B.vv, NKV * HD);
    p.seg[3] = rseg(q.idx, EPI_STORE, B.iq, (IDX_H + 1) * IDX_D);
    rfinish(p);
    rgemv(p, s);
  PROF("qsa_gemv");
    for (int t = 0; t < T; ++t) {  // the T = 1 attention kernels, row by row in stream order (row t reads the cache rows written by rows < t)
      AttnPrepArgs ap{};
      ap.ctl = ctl + t;
      ap.qg = B.qg + (size_t)t * NQ * HD * 2;
      ap.k = B.kk + (size_t)t * NKV * HD;
      ap.v = B.vv + (size_t)t * NKV * HD;
      ap.iq = B.iq + (size_t)t * (IDX_H + 1) * IDX_D;
      ap.q_norm = q.q_norm.as<bf16>();
      ap.k_norm = q.k_norm.as<bf16>();
      ap.iq_norm = q.iq_norm.as<bf16>();
      ap.ik_norm = q.ik_norm.as<bf16>();
      ap.qn = B.qn + (size_t)t * NQ * HD;
      ap.gate = B.gate + (size_t)t * NQ * HD;
      ap.iqq = B.iqq + (size_t)t * IDX_H * IDX_D;
      ap.kc = c.kc.ptr;
      ap.vc = c.vc.ptr;
      ap.raw = c.raw.as<bf16>();
      ap.ck = ck;
      ap.fp8 = fp8;
      ap.ks = q.k_scale;
      ap.vs = q.v_scale;
      attn_prep(ap, s);
      SelArgs sa{ctl + t, ap.iqq, ck, B.sel, cfg_.max_seq};
      qsa_select(sa, s);
      AttnArgs aa{};
      aa.q = ap.qn;
      aa.gate = ap.gate;
      aa.kc = c.kc.ptr;
      aa.vc = c.vc.ptr;
      aa.sel = B.sel;
      aa.part = B.attn_part;
      aa.fp8 = fp8;
      aa.scale = (float)(0.0625 * (fp8 ? (double)q.k_scale : 1.0));
      aa.vs = fp8 ? q.v_scale : 1.0f;
      aa.ao = B.ao + (size_t)t * NQ * HD;
      attn_decode(aa, s);
    }
  PROF("qsa_attn");
    RGemvParams o = base();
    o.K = 4096;
    o.x = B.ao;
    o.xstride = 4096;
    o.nseg = 1;
    o.seg[0] = rseg(q.o, EPI_COMBINE, B.attn_out, H);
    rfinish(o);
    o.Xres = Xin;
    o.inj = B.inj_a;
    o.Xout = B.Xm;
    rgemv(o, s);
  PROF("qsa_out");
  }

  RHcArgs hm = hc;
  hm.X = B.Xm;
  hm.norm_w = lw.mlp_hc.norm_w.as<float>();
  hm.down = lw.mlp_hc.down.w.as<bf16>();
  hm.inject = lw.mlp_hc.inject.w.as<bf16>();
  hm.up = lw.mlp_hc.up.w.as<bf16>();
  hm.inj = B.inj_m;
  rhc_down(hm, s);
  rhc_up_mix(hm, s);
  PROF("hc_mlp");
  const MoeW& m = lw.moe;
  RGemvParams r = base();
  r.K = 2048;
  r.x = B.bi;
  r.xstride = 2048;
  r.nseg = 2;
  r.seg[0] = rseg(m.router, EPI_STORE, B.rlog, 264);
  r.seg[1] = rseg(m.shared_gate, EPI_STORE, B.rlog + NE, 264);
  rfinish(r);
  rgemv(r, s);
  PROF("router");
  RMoeArgs ma{};
  ma.T = T;
  ma.bf16_experts = mtp;
  ma.bi = B.bi;
  ma.rlog = B.rlog;
  ma.ids = B.ids;
  ma.wts = B.wts;
  ma.u_exp = B.u_exp;
  ma.u_mask = B.u_mask;
  ma.u_slot = B.u_slot;
  ma.n_u = B.n_u;
  if (!mtp) {
    ma.w13 = m.w13.as<uint8_t>();
    ma.s13 = m.s13.as<uint8_t>();
    ma.w2 = m.w2.as<uint8_t>();
    ma.s2 = m.s2.as<uint8_t>();
    ma.qs = f.qs[L].as<float>();
  } else {
    ma.g_up = m.mtp_gate_up.as<bf16>();
    ma.g_down = m.mtp_down.as<bf16>();
  }
  ma.shg_w = m.sh_gate.w.as<bf16>();
  ma.shu_w = m.sh_up.w.as<bf16>();
  ma.shd_w = m.sh_down.w.as<bf16>();
  ma.hq = B.hq;
  ma.hd = B.hd;
  ma.Xm = B.Xm;
  ma.inj = B.inj_m;
  ma.Xout = Xout;
  rmoe_topk(ma, s);
  rmoe_union(ma, s);
  PROF("moe_topk_union");
  rmoe_gate_up(ma, s);
  PROF("moe_gate_up");
  rmoe_requant(ma, s);
  PROF("moe_requant");
  rmoe_down_combine(ma, s);
  PROF("moe_down");
}

// MTP rows: hid [T][4H] (pre-mixer states), tokens / positions from ctl[t]. Outputs the post-layer states in Xout [T][4H] and the sample hidden
// (final mixer) in mb.bi [T][H]. act (chain step): every GEMV of the step is skipped when *act == 0.
void Engine::spec_launch_mtp_rows(int T, const bf16* hid, const FastCtl* ctl, bf16* Xout, const int32_t* act) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  RowBufs& B = S.mb;
  const MtpW& mw = w_.mtp;
  cudaStream_t s = f.s;
  MtpPreArgs pa{T, w_.embed.as<bf16>(), ctl, hid, mw.pre_norm_e.as<float>(), mw.pre_norm_h.as<float>(), c_.eps, B.e1, B.h1};
  mtp_pre_norm(pa, s);
  RGemvParams e{};
  e.T = T;
  e.active = act;
  e.K = 2048;
  e.x = B.e1;
  e.xstride = 2048;
  e.nseg = 1;
  e.seg[0] = rseg(mw.fc_embedding, EPI_STORE, B.ee, H);
  rfinish(e);
  rgemv(e, s);
  for (int st = 0; st < 4; ++st) {
    RGemvParams h{};
    h.T = T;
    h.active = act;
    h.K = 2048;
    h.x = B.h1 + st * H;
    h.xstride = H4;
    h.nseg = 1;
    h.seg[0] = rseg(mw.fc_hidden, EPI_STORE, B.hh + st * H, H4);
    rfinish(h);
    rgemv(h, s);
  }
  mtp_merge_rows(B.hh, B.ee, T, B.X0, s);
  spec_launch_layer_rows(T, c_.n_layers, B.X0, Xout, ctl, true, act);
  RHcArgs hf{};
  hf.T = T;
  hf.X = Xout;
  hf.norm_w = mw.final_hc.norm_w.as<float>();
  hf.eps = c_.eps;
  hf.down = mw.final_hc.down.w.as<bf16>();
  hf.inject = nullptr;
  hf.up = mw.final_hc.up.w.as<bf16>();
  hf.part = B.part;
  hf.rr = B.rr;
  hf.bi = B.bi;
  hf.inj = nullptr;
  rhc_down(hf, s);
  rhc_up_mix(hf, s);
}

void Engine::spec_launch_verify(int T) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  RowBufs& B = S.rb;
  cudaStream_t s = f.s;
  spec_prep(S.dev, S.ctl, S.vtok, T, s);
  embed_rows(w_.embed.as<bf16>(), S.ctl, S.XA, T, s);
  PROF("embed");
  bf16* cur = S.XA;
  bf16* nxt = S.XB;
  for (int L = 0; L < c_.n_layers; ++L) {
    if (L == c_.ple_layer) spec_launch_ple_rows(T, cur);
  PROF("ple");
    bf16* out = L == c_.n_layers - 1 ? S.XF : nxt;
    spec_launch_layer_rows(T, L, cur, out, S.ctl, false, nullptr);
    if (out == nxt) std::swap(cur, nxt);
    else cur = out;
  }
  RHcArgs hf{};
  hf.T = T;
  hf.X = S.XF;
  hf.norm_w = w_.final_hc.norm_w.as<float>();
  hf.eps = c_.eps;
  hf.down = w_.final_hc.down.w.as<bf16>();
  hf.inject = nullptr;
  hf.up = w_.final_hc.up.w.as<bf16>();
  hf.part = B.part;
  hf.rr = B.rr;
  hf.bi = B.bi;
  hf.inj = nullptr;
  rhc_down(hf, s);
  rhc_up_mix(hf, s);
  PROF("final_hc");
  RGemvParams g{};
  g.T = T;
  g.K = 2048;
  g.x = B.bi;
  g.xstride = H;
  g.nseg = 1;
  g.seg[0] = rseg(w_.lm_head, EPI_ARGMAX, S.logits, VOCAB);
  rfinish(g);
  g.am_val = S.am_val;
  g.am_idx = S.am_idx;
  g.am_stride = AMS;
  const int nblk = rgemv(g, s);
  PROF("lm_head");
  if (S.sampling) {  // exact rejection sampling: processed distributions of the T rows, accept with p(draft), residual / bonus draws
    SampArgs sa{};
    sa.logits = S.logits;
    sa.V = VOCAB;
    sa.sp = S.samp;
    sa.counts = S.counts;
    sa.pbits = S.pbits;
    sa.vtok = S.vtok;
    sa.T = T;
    sa.dev_ctr = S.dev;
    sa.pos_fixed = -1;
    sa.scr = S.scr;
    sa.pacc = S.sout;
    sa.res = reinterpret_cast<int32_t*>(S.sout) + 8;
    sa.full = reinterpret_cast<int32_t*>(S.sout) + 16;
    sample_rows(sa, s);
    spec_accept_samp(S.dev, S.vtok, S.am_tok, T, S.samp, S.counts, sa.pacc, sa.res, sa.full, s);
  } else {
    argmax_rows(S.am_val, S.am_idx, nblk, AMS, T, S.am_tok, s);
    spec_accept(S.dev, S.vtok, S.am_tok, T, s);
  }
  // replay of the GDN states after a partial accept (no-op kernels when every row was committed), then the commit
  RCommitArgs ca{};
  ca.T = T;
  ca.s = S.dev;
  ca.a = S.am_tok;
  ca.vtok = S.vtok;
  ca.n_gdn = NGDN;
  for (int L = 0; L < c_.n_layers; ++L) {
    if (w_.layers[L].is_attn) continue;
    const int gi = S.gi[L];
    const GdnW& gw = w_.layers[L].gdn;
    GdnState& st = gdn_.at(L);
    RGdnArgs ga{};
    ga.T = T;
    ga.conv_out = S.g_conv + (size_t)gi * TMAX * 8192;
    ga.ba = S.g_ba + (size_t)gi * TMAX * 64;
    ga.A_log = gw.A_log.as<float>();
    ga.dt_bias = gw.dt_bias.as<float>();
    ga.Sa = st.S.as<float>();
    ga.Sb = S.S2.at(L).as<float>();
    ga.par = &S.dev->par;
    ga.nrow = &S.dev->c;
    ga.core = B.core;
    rgdn_rec(ga, s);
    ca.conv_hist[gi] = st.hist.as<bf16>();
    ca.conv_rows[gi] = S.g_qkv + (size_t)gi * TMAX * 8192;
  }
  ca.ple_hist = ple_hist_.as<bf16>();
  ca.ple_normed = B.gvn;
  spec_commit(ca, s);
  PROF("accept_replay_commit");
  // drafter catch-up over the T rows (rows beyond the committed count are harmless: their KV is rewritten by the next cycle), the draft after
  // the last committed row, and the arming of the chain
  mtp_catch_ctl(S.dev, S.mctl, S.am_tok, T, s);
  spec_launch_mtp_rows(T, S.XF, S.mctl, S.mrows, nullptr);
  PROF("mtp_rows");
  select_row(S.dev, S.mb.bi, H, S.hrow, s);
  select_row(S.dev, S.mrows, H4, S.mx2, s);
  RGemvParams lh{};
  lh.T = 1;
  lh.K = 2048;
  lh.x = S.hrow;
  lh.xstride = H;
  lh.nseg = 1;
  lh.seg[0] = rseg(w_.lm_head, EPI_STORE, S.mlogits, VOCAB);
  lh.seg[0].rows = S.nd;  // draft vocabulary: the first S.nd rows of the lm_head
  rfinish(lh);
  rgemv(lh, s);
  draft_pick(S.dev, S.mlogits, 0, S.nd, s);
  PROF("mtp_lm_draft");
  mtp_chain_arm(S.dev, s);
}

void Engine::spec_launch_chain(int) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  cudaStream_t s = f.s;
  mtp_chain_ctl(S.dev, S.mctl1, s);
  spec_launch_mtp_rows(1, S.mx2, S.mctl1, S.mx2, &S.dev->act);
  RGemvParams lh{};
  lh.T = 1;
  lh.active = &S.dev->act;
  lh.K = 2048;
  lh.x = S.mb.bi;
  lh.xstride = H;
  lh.nseg = 1;
  lh.seg[0] = rseg(w_.lm_head, EPI_STORE, S.mlogits, VOCAB);
  lh.seg[0].rows = S.nd;  // draft vocabulary: the first S.nd rows of the lm_head
  rfinish(lh);
  rgemv(lh, s);
  draft_pick(S.dev, S.mlogits, 1, S.nd, s);
}

void Engine::spec_run_graph(int key, bool graph, void (Engine::*launch)(int), int arg) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  if (!graph) {
    (this->*launch)(arg);
    return;
  }
  if (S.gpdl != f.pdl || S.gfp8 != kv_fp8_ || S.gnd != S.nd) {
    for (auto& kv : S.graphs) cudaGraphExecDestroy(kv.second);
    S.graphs.clear();
    S.gpdl = f.pdl;
    S.gfp8 = kv_fp8_;
    S.gnd = S.nd;
  }
  auto it = S.graphs.find(key);
  if (it == S.graphs.end()) {
    cudaGraph_t g;
    CUDA_CHECK(cudaStreamBeginCapture(f.s, cudaStreamCaptureModeGlobal));
    try {
      (this->*launch)(arg);
    } catch (...) {
      cudaStreamEndCapture(f.s, &g);
      throw;
    }
    CUDA_CHECK(cudaStreamEndCapture(f.s, &g));
    cudaGraphExec_t e;
    CUDA_CHECK(cudaGraphInstantiate(&e, g, 0));
    cudaGraphDestroy(g);
    it = S.graphs.emplace(key, e).first;
  }
  CUDA_CHECK(cudaGraphLaunch(it->second, f.s));
}

// ----------------------------------------------------------------------------------------------------------------- host driver
namespace {
int gate_n(const SpecDev& d, int nmax, double tau) {
  nmax = std::max(1, std::min(nmax, 7));
  if (tau <= 0) return nmax;
  double P = 1.0;
  int n = 0;
  for (int k = 0; k < nmax; ++k) {
    P *= d.conf[k];
    if (P >= tau) n = k + 1;
    else break;
  }
  return std::max(1, n);
}
}  // namespace

int32_t Engine::spec_begin(const std::vector<int64_t>& prompt, const SpecOpts& o) {
  spec_alloc();
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  const auto t0 = clk::now();
  const int T = (int)prompt.size();
  if (T < 2) throw std::runtime_error("spec_begin: the prompt needs at least 2 tokens");
  if (T + o.max_new + 16 > cfg_.max_seq) throw std::runtime_error("spec_begin: prompt + max_new + margin exceeds max_seq");
  if (o.k > 7) throw std::runtime_error("spec_begin: k <= 7");
  if (o.stop.size() > 16) throw std::runtime_error("spec_begin: at most 16 stop ids");
  S.o = o;
  S.nd = o.draft_vocab > 0 ? std::min(o.draft_vocab, VOCAB) : VOCAB;
  S.active = true;
  S.done = false;
  S.n_cycles = S.n_tokens = S.n_rows = 0;
  S.ms_cycles = 0;
  for (int i = 0; i < 8; ++i) S.alpha_num[i] = S.alpha_den[i] = 0;
  const int CH = std::max(64, (o.chunk / 64) * 64);
  snap_taken_ = false;
  if (o.resume > 0) {  // Q7: continue from the restored snapshot (state, KV rows [0, resume), MTP rows [0, resume) are those of the same prompt prefix)
    if (o.resume % CH != 0 || o.resume >= T) {
      S.active = false;
      throw std::runtime_error("spec_begin: resume must be a multiple of the chunk and below the prompt size");
    }
    if (pos_ != o.resume) {
      S.active = false;
      throw std::runtime_error("spec_begin: resume does not match the restored position");
    }
    kv_.at(c_.n_layers).len = o.resume;
  } else {
    reset();
    mtp_reset();
  }
  fast_set_pdl(o.pdl);
  f.pdl = o.pdl;
  std::vector<uint16_t> hid, x4, smp, x2, hid_last, x4_last;
  const bool fast_mtp = mtp_pf_fast_;  // Q8
  mtp_pf_begin_stats();
  for (int c0 = o.resume; c0 < T; c0 += CH) {
    if (o.cancel && o.cancel->load()) {
      S.active = false;
      throw SpecCancelled();
    }
    if (o.snap_at > 0 && c0 == o.snap_at && c0 > o.resume) {  // chunk boundary: the state here is that of a cold run's prefill at this position
      snapshot();
      snap_taken_ = true;
    }
    // ---- Q8 (multi-entry prefix cache, session.cpp): chunk-boundary snapshot hook and copy-on-write hook; both empty outside the serving Runner
    if (o.on_boundary && c0 > o.resume) o.on_boundary(c0);
    const int n = std::min(CH, T - c0);
    if (o.pre_write) o.pre_write(c0, c0 + n);
    // ---- end Q8
    std::vector<int64_t> sub(prompt.begin() + c0, prompt.begin() + c0 + n);
    const bool last = c0 + n == T;
    const int m = last ? n - 1 : n;  // the last prompt row pairs with the first generated token
    // Q8: with the fast drafter prefill the pre-mixer state of the chunk stays on the device (only the last row is read back); the drafter chunk
    // runs right after the main chunk (pf_q4m_mtp.cpp). Otherwise the Q5 path: the whole chunk to the host, reference mtp_forward.
    const auto tmain = clk::now();
    prefill(sub, -1, CH, fast_mtp ? 1 : n, hid, x4);
    const double ms_main = ms_since(tmain);
    if (fast_mtp) {
      if (m > 0) {
        std::vector<int64_t> ids_m(prompt.begin() + c0 + 1, prompt.begin() + c0 + 1 + m);
        mtp_pf_chunk(ids_m.data(), m, c0);
      }
      mtp_pf_note(ms_main, 0.0, true);
    } else {
      const auto tm = clk::now();
      if (m > 0) {
        std::vector<int64_t> ids_m(prompt.begin() + c0 + 1, prompt.begin() + c0 + 1 + m);
        std::vector<uint16_t> xm(x4.begin(), x4.begin() + (size_t)m * H4);
        mtp_forward(ids_m, xm, c0, smp, x2);
      }
      mtp_pf_note(ms_main, ms_since(tm), false);
    }
    if (last) {
      hid_last.assign(hid.end() - H, hid.end());
      x4_last.assign(x4.end() - H4, x4.end());
    }
  }
  S.sampling = o.sample && (o.sp.temperature > 0.f || o.sp.repetition_penalty != 1.f || o.sp.presence_penalty != 0.f || o.sp.frequency_penalty != 0.f);
  int32_t tok0;
  if (S.sampling) {  // the first token is sampled from the prefill logits (the reference lm_head row), counted, prompt bitmap set
    samp_setup(o.sp, prompt);
    tok0 = samp_token(logits(hid_last, 1), T - 1);
  } else {
    tok0 = (int32_t)argmax_logits(hid_last, 1)[0];
  }
  {
    std::vector<int64_t> ids1{tok0};
    mtp_forward(ids1, x4_last, T - 1, smp, x2);
    mtp_pf_set_sample(smp);  // Q8 test seam
  }
  // first draft from the drafter's own sample hidden (reference lm_head, host softmax)
  std::vector<uint16_t> lg = logits(smp, 1);
  int d0 = 0;
  float best = -INFINITY;
  std::vector<float> lf(VOCAB);
  for (int i = 0; i < S.nd; ++i) {
    uint32_t u = (uint32_t)lg[i] << 16;
    std::memcpy(&lf[i], &u, 4);
    if (lf[i] > best) {
      best = lf[i];
      d0 = i;
    }
  }
  double sum = 0;
  for (int i = 0; i < S.nd; ++i) sum += std::exp((double)lf[i] - (double)best);
  CUDA_CHECK(cudaDeviceSynchronize());
  // compressed keys: main layers (fast_begin) and the MTP layer
  fast_begin(o.pdl);
  {
    AttnCache& mc = kv_.at(c_.n_layers);
    const int nb = T / IDX_G;
    ck_build(mc.raw.as<bf16>(), nb, w_.mtp.layer.qsa.ik_norm.as<bf16>(), S.mck.as<bf16>(), f.s);
  }
  CUDA_CHECK(cudaMemcpyAsync(S.mx2, x2.data() + 0, (size_t)H4 * 2, cudaMemcpyHostToDevice, f.s));
  SpecDev h{};
  h.tok = tok0;
  h.pos = T;
  h.par = 0;
  h.c = 0;
  h.ple_ctx[0] = ple_ctx_[0];
  h.ple_ctx[1] = ple_ctx_[1];
  h.max_new = o.max_new;
  h.gen = 1;
  h.n_stop = (int)o.stop.size();
  h.max_seq = cfg_.max_seq;
  for (size_t i = 0; i < o.stop.size(); ++i) h.stop[i] = o.stop[i];
  h.conf_tau = o.tau > 0 ? o.tau : 0.f;
  h.draft[0] = d0;
  h.conf[0] = (float)(1.0 / sum);
  h.n_prod = 1;
  h.mpos = T;
  h.act = 1;
  CUDA_CHECK(cudaMemcpyAsync(S.dev, &h, sizeof h, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  S.last = h;
  const bool stops = std::find(o.stop.begin(), o.stop.end(), tok0) != o.stop.end();
  S.done = stops || o.max_new <= 1;
  S.K_next = o.k > 0 ? o.k : 2;
  S.T_next = 2;
  S.ms_begin = ms_since(t0);
  return tok0;
}

bool Engine::spec_done() const { return spec_ && spec_->done; }

std::vector<int32_t> Engine::spec_cycle() {
  if (!spec_ || !spec_->active) throw std::runtime_error("spec_cycle: call spec_begin first");
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  if (S.done) return {};
  const SpecOpts& o = S.o;
  const auto t0 = clk::now();
  if (S.last.pos + 10 > cfg_.max_seq) throw std::runtime_error("spec_cycle: no room left in the sequence");
  const int Kt = std::max(1, std::min(S.K_next, 7));
  const int T = std::max(2, std::min(S.T_next, 8));
  const float tau = o.tau > 0 ? o.tau : 0.f;
  std::memcpy(S.pcfg, &tau, 4);
  CUDA_CHECK(cudaMemcpyAsync(&S.dev->conf_tau, S.pcfg, 4, cudaMemcpyHostToDevice, f.s));
  spec_run_graph(T + (S.sampling ? 32 : 0), o.graph, &Engine::spec_launch_verify, T);
  for (int i = 1; i < Kt; ++i) spec_run_graph(100, o.graph, &Engine::spec_launch_chain, 0);
  CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  const SpecDev& d = *S.host;
  S.last = d;
  std::vector<int32_t> out(d.emit, d.emit + std::max(0, std::min(d.n_emit, 8)));
  S.done = d.done != 0;
  S.n_cycles += 1;
  S.n_tokens += (int64_t)out.size();
  S.n_rows += T;
  S.ms_cycles += ms_since(t0);
  // next cycle: drafts that exist (n_prod) limited by the target K, then the prefix-confidence gate
  if (o.k > 0) {
    S.K_next = o.k;
  } else {  // auto-K: maximise E[tokens](K) / cycle_ms(K) with the measured conditional acceptance per draft position (priors from the Q5 measurements)
    static const double kPrior[7] = {0.82, 0.55, 0.45, 0.40, 0.40, 0.40, 0.40};
    const double kW = 6.0;
    const double lm = 4.35 * (double)S.nd / (double)VOCAB;  // one drafter lm_head over the draft vocabulary (ms)
    const double step = kRowMs + kChainMs + lm;             // one more draft: verify row + chain step
    double best = -1, prod = 1.0, e = 1.0;
    int bk = 1;
    double sc[8] = {0};
    for (int k = 1; k <= 5; ++k) {
      const double al = (d.acc_pos[k - 1] + kW * kPrior[k - 1]) / (d.try_pos[k - 1] + kW);
      prod *= al;
      e += prod;
      sc[k] = e / (kCycBase + (double)k * step);
      if (sc[k] > best) {
        best = sc[k];
        bk = k;
      }
    }
    if (S.K_next >= 1 && S.K_next <= 5 && best < 1.02 * sc[S.K_next]) bk = S.K_next;  // hysteresis
    S.K_next = bk;
  }
  const int navail = std::min(d.n_prod, S.K_next);
  S.T_next = 1 + gate_n(d, navail, o.tau > 0 ? o.tau : 0.0);
  return out;
}

int32_t Engine::spec_end() {
  if (!spec_ || !spec_->active) throw std::runtime_error("spec_end: no active speculation");
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  const SpecDev d = *S.host;
  if (d.par) {  // the live GDN state is in the second buffer: copy it back so the single-buffer paths continue from it
    for (auto& [L, g] : gdn_) CUDA_CHECK(cudaMemcpyAsync(g.S.ptr, S.S2.at(L).ptr, g.S.bytes, cudaMemcpyDeviceToDevice, f.s));
    SpecDev z = d;
    z.par = 0;
    CUDA_CHECK(cudaMemcpyAsync(S.dev, &z, sizeof z, cudaMemcpyHostToDevice, f.s));
    CUDA_CHECK(cudaStreamSynchronize(f.s));
  }
  pos_ = d.pos;
  ple_ctx_[0] = d.ple_ctx[0];
  ple_ctx_[1] = d.ple_ctx[1];
  f.ck_pos = pos_;
  for (auto& [L, c] : kv_)
    if (L != c_.n_layers) c.len = pos_;
  S.active = false;
  return d.tok;
}

std::vector<int32_t> Engine::spec_generate(const std::vector<int64_t>& prompt, const SpecOpts& o) {
  std::vector<int32_t> out;
  const int32_t t0 = spec_begin(prompt, o);
  out.push_back(t0);
  while (!spec_done() && (int)out.size() < o.max_new) {
    std::vector<int32_t> e = spec_cycle();
    for (int32_t t : e) out.push_back(t);
  }
  spec_end();
  if ((int)out.size() > o.max_new) out.resize(o.max_new);
  return out;
}

std::map<std::string, double> Engine::spec_stats() {
  std::map<std::string, double> r;
  if (!spec_) return r;
  SpecCtx& S = *spec_;
  const SpecDev& d = S.last;
  r["cycles"] = (double)S.n_cycles;
  r["tokens"] = (double)S.n_tokens;
  r["rows"] = (double)S.n_rows;
  r["ms_cycles"] = S.ms_cycles;
  r["ms_begin"] = S.ms_begin;
  r["tok_per_cycle"] = S.n_cycles ? (double)S.n_tokens / (double)S.n_cycles : 0.0;
  for (int i = 0; i < 9; ++i) r["hist" + std::to_string(i)] = d.hist[i];
  for (int k = 0; k < 7; ++k) {
    r["try" + std::to_string(k + 1)] = d.try_pos[k];
    r["acc" + std::to_string(k + 1)] = d.acc_pos[k];
    r["alpha" + std::to_string(k + 1)] = d.try_pos[k] ? (double)d.acc_pos[k] / (double)d.try_pos[k] : 0.0;
  }
  return r;
}

// ----------------------------------------------------------------------------------------------------------------- test seams
void Engine::spec_test_verify(const std::vector<int32_t>& toks, int force_c, bool graph, bool pdl, std::vector<uint16_t>& logits,
                              std::vector<int32_t>& argmax, int& committed, std::vector<uint16_t>& x4) {
  spec_alloc();
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  const int T = (int)toks.size();
  if (T < 2 || T > 8) throw std::runtime_error("spec_test_verify: 2..8 rows");
  fast_set_pdl(pdl);
  f.pdl = pdl;
  if (f.ck_pos != pos_) throw std::runtime_error("spec_test_verify: call fast_begin first");
  CUDA_CHECK(cudaDeviceSynchronize());
  SpecDev h{};
  h.tok = toks[0];
  h.pos = pos_;
  h.par = 0;
  h.ple_ctx[0] = ple_ctx_[0];
  h.ple_ctx[1] = ple_ctx_[1];
  h.max_new = 1 << 30;
  h.gen = 1;
  h.max_seq = cfg_.max_seq;
  for (int i = 1; i < T; ++i) h.draft[i - 1] = toks[i];
  h.n_prod = T - 1;
  h.force_c = force_c;
  h.mpos = pos_;
  h.act = 0;
  CUDA_CHECK(cudaMemcpy(S.dev, &h, sizeof h, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(S.mx2, 0, (size_t)H4 * 2));  // the drafter state is not under test
  S.sampling = false;
  spec_run_graph(T, graph, &Engine::spec_launch_verify, T);
  CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
  logits.resize((size_t)T * VOCAB);
  x4.resize((size_t)T * H4);
  argmax.resize(T);
  CUDA_CHECK(cudaMemcpyAsync(logits.data(), S.logits, logits.size() * 2, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaMemcpyAsync(x4.data(), S.XF, x4.size() * 2, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaMemcpyAsync(argmax.data(), S.am_tok, (size_t)T * 4, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  committed = S.host->c;
  S.last = *S.host;
  S.active = true;
  spec_end();
}

void Engine::spec_test_mtp(const std::vector<int32_t>& ids, const std::vector<uint16_t>& X4, int pos0, std::vector<uint16_t>& sample,
                           std::vector<uint16_t>& X2) {
  spec_alloc();
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  const int T = (int)ids.size();
  if (T < 1 || T > 8) throw std::runtime_error("spec_test_mtp: 1..8 rows");
  CUDA_CHECK(cudaDeviceSynchronize());
  AttnCache& mc = kv_.at(c_.n_layers);
  ck_build(mc.raw.as<bf16>(), pos0 / IDX_G, w_.mtp.layer.qsa.ik_norm.as<bf16>(), S.mck.as<bf16>(), f.s);
  std::vector<FastCtl> hc(T);
  for (int t = 0; t < T; ++t) {
    hc[t] = FastCtl{};
    hc[t].tok = ids[t];
    hc[t].pos = pos0 + t;
  }
  CUDA_CHECK(cudaMemcpyAsync(S.mctl, hc.data(), sizeof(FastCtl) * T, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaMemcpyAsync(S.XA, X4.data(), X4.size() * 2, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  spec_launch_mtp_rows(T, S.XA, S.mctl, S.mrows, nullptr);
  sample.resize((size_t)T * H);
  X2.resize((size_t)T * H4);
  CUDA_CHECK(cudaMemcpyAsync(sample.data(), S.mb.bi, sample.size() * 2, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaMemcpyAsync(X2.data(), S.mrows, X2.size() * 2, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  kv_.at(c_.n_layers).len = pos0 + T;
}

// Per-stage GPU ms of one verify pass (T rows) or one chain step, eager, PDL off, averaged over `iters` passes from the current (speculating) state.
std::map<std::string, double> Engine::spec_profile(int T, int iters, bool chain) {
  if (!spec_ || !spec_->active) throw std::runtime_error("spec_profile: call spec_begin first");
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  std::map<std::string, double> r;
  const bool pdl0 = f.pdl;
  fast_set_pdl(false);
  g_ps = f.s;
  for (int it = 0; it < iters + 1; ++it) {
    for (auto& p : g_pev) cudaEventDestroy(p.second);
    g_pev.clear();
    CUDA_CHECK(cudaStreamSynchronize(f.s));
    g_prof = true;
    prof_mark("start");
    if (chain) spec_launch_chain();
    else spec_launch_verify(T);
    prof_mark("end");
    g_prof = false;
    CUDA_CHECK(cudaStreamSynchronize(f.s));
    if (it == 0) continue;  // warm-up pass
    for (size_t i = 1; i < g_pev.size(); ++i) {
      float ms = 0.f;
      cudaEventElapsedTime(&ms, g_pev[i - 1].second, g_pev[i].second);
      r[std::string(g_pev[i].first)] += ms / iters;
    }
    float tot = 0.f;
    cudaEventElapsedTime(&tot, g_pev.front().second, g_pev.back().second);
    r["total"] += tot / iters;
  }
  fast_set_pdl(pdl0);
  return r;
}

// ----------------------------------------------------------------------------------------------------------------- sampling
namespace {
bool greedy_pen(const Engine::SamplingParams& sp) {
  return sp.temperature == 0.f && (sp.repetition_penalty != 1.f || sp.presence_penalty != 0.f || sp.frequency_penalty != 0.f);
}
SampDev make_sampdev(const Engine::SamplingParams& sp, int v_valid, int flags_extra) {
  if (!std::isfinite(sp.temperature) || sp.temperature < 0.f) throw std::runtime_error("sampling: temperature must be finite and >= 0");
  if (!(sp.top_p > 0.f && sp.top_p <= 1.f)) throw std::runtime_error("sampling: top_p must be in (0, 1]");
  if (!(sp.min_p >= 0.f && sp.min_p <= 1.f)) throw std::runtime_error("sampling: min_p must be in [0, 1]");
  if (sp.top_k < 0) throw std::runtime_error("sampling: top_k must be >= 0");
  if (!(sp.repetition_penalty > 0.f) || !std::isfinite(sp.repetition_penalty)) throw std::runtime_error("sampling: repetition_penalty must be > 0");
  if (!std::isfinite(sp.presence_penalty) || !std::isfinite(sp.frequency_penalty)) throw std::runtime_error("sampling: penalties must be finite");
  const bool gp = greedy_pen(sp);
  if (!gp && !(sp.temperature > 0.f)) throw std::runtime_error("sampling: temperature must be > 0");
  SampDev d{};
  d.temperature = sp.temperature;
  d.top_p = sp.top_p;
  d.min_p = sp.min_p;
  d.rep = sp.repetition_penalty;
  d.pres = sp.presence_penalty;
  d.freq = sp.frequency_penalty;
  d.top_k = sp.top_k;
  d.v_valid = v_valid;
  d.flags = (gp ? SAMP_F_GREEDY_PEN : 0) | flags_extra;
  d.seed = sp.seed;
  return d;
}
}  // namespace

void Engine::set_vocab_valid(int v) { vocab_valid_ = std::max(1, std::min(v, VOCAB)); }

void Engine::samp_setup(const SamplingParams& sp, const std::vector<int64_t>& prompt) {
  spec_alloc();
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  SampDev d = make_sampdev(sp, vocab_valid_, 0);
  std::vector<uint32_t> bits((size_t)VOCAB / 32 + 2, 0u);
  for (int64_t t : prompt)
    if (t >= 0 && t < VOCAB) bits[t >> 5] |= 1u << (t & 31);
  CUDA_CHECK(cudaMemcpyAsync(S.samp, &d, sizeof d, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaMemsetAsync(S.counts, 0, (size_t)VOCAB * 4, f.s));
  CUDA_CHECK(cudaMemcpyAsync(S.pbits, bits.data(), bits.size() * 4, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  S.samp_ready = true;
}

int32_t Engine::samp_token(const std::vector<uint16_t>& lg, int pos) {
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  if (!S.samp_ready) throw std::runtime_error("samp_token: call samp_setup first");
  if ((int)lg.size() != VOCAB) throw std::runtime_error("samp_token: logits size");
  CUDA_CHECK(cudaMemcpyAsync(S.logits, lg.data(), (size_t)VOCAB * 2, cudaMemcpyHostToDevice, f.s));
  SampArgs a{};
  a.logits = S.logits;
  a.V = VOCAB;
  a.sp = S.samp;
  a.counts = S.counts;
  a.pbits = S.pbits;
  a.T = 1;
  a.pos_fixed = pos;
  a.scr = S.scr;
  a.pacc = S.sout;
  a.res = reinterpret_cast<int32_t*>(S.sout) + 8;
  a.full = reinterpret_cast<int32_t*>(S.sout) + 16;
  sample_rows(a, f.s);
  samp_count(a.full, S.counts, f.s);
  int32_t tok = 0;
  CUDA_CHECK(cudaMemcpyAsync(&tok, a.full, 4, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  return tok;
}

std::vector<int32_t> Engine::samp_counts() {
  SpecCtx& S = *spec_;
  std::vector<int32_t> c(VOCAB);
  CUDA_CHECK(cudaMemcpyAsync(c.data(), S.counts, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost, fast_->s));
  CUDA_CHECK(cudaStreamSynchronize(fast_->s));
  return c;
}

void Engine::spec_sampler_test(const SamplingParams& sp, const uint16_t* lg, int R, const int32_t* counts, const uint32_t* pbits, const int32_t* vtok,
                               int pos, std::vector<float>& p, std::vector<float>& pacc, std::vector<int32_t>& res, std::vector<int32_t>& full, int flags) {
  spec_alloc();
  if (R < 1 || R > TMAX) throw std::runtime_error("sampler_test: 1..8 rows");
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  SampDev d = make_sampdev(sp, vocab_valid_, flags);
  CUDA_CHECK(cudaMemcpyAsync(S.samp, &d, sizeof d, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaMemcpyAsync(S.logits, lg, (size_t)R * VOCAB * 2, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaMemcpyAsync(S.counts, counts, (size_t)VOCAB * 4, cudaMemcpyHostToDevice, f.s));
  CUDA_CHECK(cudaMemcpyAsync(S.pbits, pbits, ((size_t)VOCAB / 32 + 2) * 4, cudaMemcpyHostToDevice, f.s));
  int32_t vt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < R; ++i) vt[i] = vtok[i];
  CUDA_CHECK(cudaMemcpyAsync(S.vtok, vt, 32, cudaMemcpyHostToDevice, f.s));
  DeviceBuffer pd = DeviceBuffer::alloc((size_t)R * VOCAB * 4);
  SampArgs a{};
  a.logits = S.logits;
  a.V = VOCAB;
  a.sp = S.samp;
  a.counts = S.counts;
  a.pbits = S.pbits;
  a.vtok = S.vtok;
  a.T = R;
  a.pos_fixed = pos;
  a.scr = S.scr;
  a.pacc = S.sout;
  a.res = reinterpret_cast<int32_t*>(S.sout) + 8;
  a.full = reinterpret_cast<int32_t*>(S.sout) + 16;
  a.pdump = pd.as<float>();
  sample_rows(a, f.s);
  p.resize((size_t)R * VOCAB);
  pacc.assign(8, 0.f);
  res.assign(8, 0);
  full.assign(8, 0);
  CUDA_CHECK(cudaMemcpyAsync(p.data(), pd.ptr, (size_t)R * VOCAB * 4, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaMemcpyAsync(pacc.data(), a.pacc, 32, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaMemcpyAsync(res.data(), a.res, 32, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaMemcpyAsync(full.data(), a.full, 32, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
}

void Engine::spec_sampler_draws(const SamplingParams& sp, const uint16_t* row, int x, int n, std::vector<float>& pa, std::vector<int32_t>& rr,
                                std::vector<int32_t>& ff) {
  samp_setup(sp, {});
  SpecCtx& S = *spec_;
  cudaStream_t s = fast_->s;
  for (int r = 0; r < 2; ++r) CUDA_CHECK(cudaMemcpyAsync(S.logits + (size_t)r * VOCAB, row, (size_t)VOCAB * 2, cudaMemcpyHostToDevice, s));
  int32_t vt[8] = {0, x, 0, 0, 0, 0, 0, 0};
  CUDA_CHECK(cudaMemcpyAsync(S.vtok, vt, 32, cudaMemcpyHostToDevice, s));
  DeviceBuffer dpacc = DeviceBuffer::alloc((size_t)n * 32), dres = DeviceBuffer::alloc((size_t)n * 32), dfull = DeviceBuffer::alloc((size_t)n * 32);
  SampArgs a{};
  a.logits = S.logits;
  a.V = VOCAB;
  a.sp = S.samp;
  a.counts = S.counts;
  a.pbits = S.pbits;
  a.vtok = S.vtok;
  a.T = 2;
  a.scr = S.scr;
  for (int i = 0; i < n; ++i) {
    a.pos_fixed = 4 * i;
    a.pacc = dpacc.as<float>() + 8 * (size_t)i;
    a.res = dres.as<int32_t>() + 8 * (size_t)i;
    a.full = dfull.as<int32_t>() + 8 * (size_t)i;
    sample_rows(a, s);
  }
  std::vector<float> pacc((size_t)n * 8);
  std::vector<int32_t> res((size_t)n * 8), full((size_t)n * 8);
  CUDA_CHECK(cudaMemcpyAsync(pacc.data(), dpacc.ptr, (size_t)n * 32, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(res.data(), dres.ptr, (size_t)n * 32, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(full.data(), dfull.ptr, (size_t)n * 32, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  pa.resize(n);
  rr.resize(n);
  ff.resize(n);
  for (int i = 0; i < n; ++i) {
    pa[i] = pacc[(size_t)i * 8];
    rr[i] = res[(size_t)i * 8];
    ff[i] = full[(size_t)i * 8 + 1];
  }
}

void Engine::spec_accept_seam(const float* p, const int32_t* d, int L, int V, int K, int n_trials, uint64_t seed, std::vector<uint64_t>& h1,
                              std::vector<uint64_t>& h2, std::vector<uint64_t>& hc) {
  spec_alloc();
  cudaStream_t s = fast_->s;
  DeviceBuffer dp = DeviceBuffer::alloc((size_t)L * V * 4), dd = DeviceBuffer::alloc((size_t)L * 4), d1 = DeviceBuffer::alloc((size_t)V * 8),
               d2 = DeviceBuffer::alloc((size_t)V * V * 8), dc = DeviceBuffer::alloc((size_t)(K + 1) * 8);
  CUDA_CHECK(cudaMemcpyAsync(dp.ptr, p, (size_t)L * V * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dd.ptr, d, (size_t)L * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemsetAsync(d1.ptr, 0, (size_t)V * 8, s));
  CUDA_CHECK(cudaMemsetAsync(d2.ptr, 0, (size_t)V * V * 8, s));
  CUDA_CHECK(cudaMemsetAsync(dc.ptr, 0, (size_t)(K + 1) * 8, s));
  spec_accept_test(dp.as<float>(), dd.as<int32_t>(), V, K, n_trials, seed, d1.as<unsigned long long>(), d2.as<unsigned long long>(),
                   dc.as<unsigned long long>(), s);
  h1.resize(V);
  h2.resize((size_t)V * V);
  hc.resize(K + 1);
  CUDA_CHECK(cudaMemcpyAsync(h1.data(), d1.ptr, (size_t)V * 8, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(h2.data(), d2.ptr, (size_t)V * V * 8, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(hc.data(), dc.ptr, (size_t)(K + 1) * 8, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
}

}  // namespace q4m
