// Q5 speculative decoding driver (docs/qwen4_plan.md Q5): the verify pass (T = 2..8 rows through the multi-row kernels of spec_*.cu, bitwise the T = 1
// fast step per row), the BF16 MTP drafter (catch-up rows inside the verify graph + a chain graph of single-row steps with confidence gating), the cycle
// loop with ONE host synchronisation per cycle, the policy (fixed K / auto-K, prefix-confidence gating) and the test seams.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/screen_head.hpp"  // SH2
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_ctx.hpp"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/tc_rows.hpp"  // TC1
#include "engine_q4m/spec_ctx.hpp"

#include "engine_q4m/ple_q4m_stage.hpp"  // PLE offload
#include "engine_q4m/dflash_q4m.hpp"      // DQ: df_quantize

namespace q4m {
namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

// auto-K cost model (ms): cycle(K) = base + lm + K * (row + chain + lm), lm = one drafter lm_head over the draft vocabulary (4.35 ms * nd / VOCAB), row = one more
// verify row, chain = one more chain step (without its lm_head), base = the rest of a K = 0 cycle (a cycle that verifies only the pending token), samp = what a
// sampled cycle pays on top (sampler of the verify rows and of the drafts); prior = conditional acceptance priors of the first five draft positions (weight kW
// cycles). kAutoKNew = the recalibration of docs/qwen4_mtp_k.md (MTP weights 1207, after K1 / K2 / SH2: fixed-K cycle times 21.0 / 24.8 / 28.4 / 31.5 / 35.0 ms at
// K = 1..5, 128 context, 4 more ms per K at 32K; sampled +0.2 ms). The priors are deliberately NOT the measured acceptance of the new MTP (about .75 / .68 / .64 /
// .7 / .63): priors at the measured level made the policy try K = 3 on prompts where it loses 3 - 7 %, a conservative deep prior keeps K = 2, the measured
// optimum on average. kAutoKOld = the Q5 / speed-hunt constants (18.2 / 2.6 / 0.8); DGXI_AUTOK_CONSTS=old selects them for A/B runs (read once per cycle).
// Auto-K never changes what is generated, only how many drafts a cycle verifies.
struct AutoKModel {
  double base, row, chain, samp;
  double prior[5];
};
constexpr AutoKModel kAutoKOld = {18.2, 2.6, 0.8, 0.0, {0.82, 0.55, 0.45, 0.40, 0.40}};
constexpr AutoKModel kAutoKNew = {17.6, 2.3, 0.83, 0.2, {0.82, 0.55, 0.45, 0.40, 0.40}};
// TC2: with DGXI_TC_ROWS=1 the verify rows are cheaper: fixed-K cycle times (T = K + 1 = 2..6, mean of strata128 and l32k, repacked weights) 23.1 / 26.9 / 30.6 /
// 34.2 / 37.8 ms against 22.5 / 27.0 / 31.6 / 35.6 / 39.9 off: slope 3.67 ms per draft instead of 4.2, so row = 1.7 (chain and lm_head unchanged) and base = 18.3.
// Same priors, same history-only inputs: only the cost side moves. DGXI_AUTOK_CONSTS=old / new still force a table.
constexpr AutoKModel kAutoKTc = {18.3, 1.7, 0.83, 0.2, {0.82, 0.55, 0.45, 0.40, 0.40}};
const AutoKModel& autok_model() {
  const char* e = std::getenv("DGXI_AUTOK_CONSTS");
  if (e && std::string(e) == "old") return kAutoKOld;
  if (e && std::string(e) == "new") return kAutoKNew;
  if (e && std::string(e) == "tc") return kAutoKTc;
  return tc_rows_on() ? kAutoKTc : kAutoKNew;
}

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

}  // namespace


void Engine::spec_alloc() {
  if (spec_) return;
  if (!w_.mtp.loaded) throw std::runtime_error("q4m spec: the MTP layer is not loaded");
  fast_alloc();
  auto sp = std::make_shared<SpecCtx>();
  SpecCtx& S = *sp;
  S.pool = DeviceBuffer::alloc((size_t)240 << 20);
  CUDA_CHECK(cudaMemset(S.pool.ptr, 0, S.pool.bytes));  // review 3 (q10 H9): scratch the chain-skip path reads before any kernel wrote it (S.mctl1)
  S.devB = S.take<SpecDev>(kMaxSlots);  // Q9: one block per slot; S.dev follows the bound slot
  S.dev = S.devB;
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
  S.mx2B = S.take<bf16>((size_t)kMaxSlots * H4);
  S.mx2 = S.mx2B;
  S.hrowB = S.take<bf16>((size_t)kMaxSlots * H);
  S.mlogitsB = S.take<bf16>((size_t)kMaxSlots * VOCAB);
  S.mrows = S.take<bf16>((size_t)TMAX * H4);
  S.hrow = S.take<bf16>(H);
  S.mlogits = S.take<bf16>(VOCAB);
  S.sampB = S.take<SampDev>(kMaxSlots);
  S.samp = S.sampB;
  S.countsB = S.take<int32_t>((size_t)kMaxSlots * VOCAB);
  S.counts = S.countsB;
  S.pbitsB = S.take<uint32_t>((size_t)kMaxSlots * (VOCAB / 32 + 2));
  S.pbits = S.pbitsB;
  S.scr = S.take<float>((size_t)TMAX * VOCAB);
  S.sout = S.take<float>(64);
  S.qtokB = S.take<float>((size_t)kMaxSlots * 8 * VOCAB);  // M1 (zeroed with the pool; pf_finish resets the bound slot's block)
  S.qtok = S.qtokB;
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
    B.oq = S.take<bf16>((size_t)TMAX * 4096);
    B.sel = S.take<int32_t>(2052);
    B.attn_part = S.take<float>(ATTN_PART_ROW);
    B.selL = S.take<int32_t>((size_t)ATTN_LANES * 2052);
    B.partL = S.take<float>((size_t)ATTN_LANES * ATTN_PART_ROW);
    B.opws = S.take<float>(qsa_onepass_ws_floats(cfg_.max_seq));  // QS
    B.rlog = S.take<bf16>((size_t)TMAX * 264);
    B.ids = S.take<int32_t>((size_t)TMAX * 8);
    B.wts = S.take<float>((size_t)TMAX * 8);
    B.u_exp = S.take<int32_t>(128);
    B.u_mask = S.take<uint32_t>(128);
    B.u_slot = S.take<int8_t>(128 * 16);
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
  CUDA_CHECK(cudaMemset(S.rb.n_u, 0, 16));  // n_u[1]: arrival counter of the fused top-k / union kernel
  CUDA_CHECK(cudaMemset(S.mb.n_u, 0, 16));
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&S.host), sizeof(SpecDev), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&S.hostB), sizeof(SpecDev) * kMaxSlots, cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&S.pcfg), 16 + 32,  /* PLD2: + 8 int32 pinned drafts (S.pcfg + 4) */ cudaHostAllocDefault));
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
    // PLE offload: shadow = resident kernel + the ids it hashes (compared with the staged tags); disk = the staged kernel (spec_cycle staged the rows)
    PleArgs pa{S.ctl + t, p.rows.as<uint8_t>(), p.scale, f.ple_mult.as<int64_t>(), f.ple_sizes.as<int64_t>(), f.ple_off.as<int64_t>(), c_.eos,
               B.ple_rows + (size_t)t * H, (ple_ && ple_->shadow()) ? static_cast<int64_t*>(ple_->sh_ids.ptr) + t * 16 : nullptr};
    if (p.staged) ple_lookup_dev_staged(pa, ple_->dev_late(ple_->vr, (int64_t)t * 16), s);  // late staging: waits for the host's flag
    else ple_lookup_dev(pa, s);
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
  hc.bi2 = mtp ? nullptr : tap_bi_;  // K1 fix 5: the DFlash tap of this layer is exactly this pair's output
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
    const bool tc1 = tc_rows_on();  // TC1: the TC kernel takes the raw core rows and runs the gated norm + MXFP8 codes itself
    if (!tc1) rgnorm_rows(B.core, B.z, 4096, g.norm_w.as<bf16>(), c_.eps, B.oq, T, s);  // the gated norm + qdq once per row, not once per CTA
    RGemvParams o = base();
    o.K = 4096;
    if (tc1) {
      o.x = B.core;
      o.pro = PRO_GDNNORM;
      o.z = B.z;
      o.gnorm_w = g.norm_w.as<bf16>();
      o.eps = c_.eps;
    } else {
      o.xq = B.oq;
    }
    o.xstride = 4096;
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
    const bool d8 = mtp && dq_.dense8;  // DQ: the drafter's W8A16 attention projections
    p.seg[0] = rseg(d8 ? dq_.q : q.q, EPI_STORE, B.qg, NQ * HD * 2);
    p.seg[1] = rseg(d8 ? dq_.k : q.k, EPI_STORE, B.kk, NKV * HD);
    p.seg[2] = rseg(d8 ? dq_.v : q.v, EPI_STORE, B.vv, NKV * HD);
    p.seg[3] = rseg(q.idx, EPI_STORE, B.iq, (IDX_H + 1) * IDX_D);
    rfinish(p);
    rgemv(p, s);
  PROF("qsa_gemv");
    auto row_args = [&](int t, int32_t* sel, float* part, AttnPrepArgs& ap, SelArgs& sa, AttnArgs& aa) {
      ap = AttnPrepArgs{};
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
      sa = SelArgs{ctl + t, ap.iqq, ck, sel, cfg_.max_seq, f.sel_ws.as<float>()};  // LX: ws
      aa = AttnArgs{};
      aa.q = ap.qn;
      aa.gate = ap.gate;
      aa.kc = c.kc.ptr;
      aa.vc = c.vc.ptr;
      aa.sel = sel;
      aa.part = part;
      aa.fp8 = fp8;
      aa.scale = (float)(0.0625 * (fp8 ? (double)q.k_scale : 1.0));
      aa.vs = fp8 ? q.v_scale : 1.0f;
      aa.ao = B.ao + (size_t)t * NQ * HD;
    };
    if (qsa_onepass_on() && T >= 1 && T <= ATTN_LANES) {
      // QS (DGXI_QSA_ONEPASS=1): the preps in stream order, then ONE score pass over the compressed keys for all T rows + the exact select, then the lane attention.
      // Per row bitwise the per-row path (docs/qwen4_results.md QS). Works in both graph variants (no long-select kernels).
      AttnLanes al{};
      SelArgs unused{};
      for (int t = 0; t < T; ++t) {
        AttnPrepArgs ap;
        row_args(t, B.selL + (size_t)t * 2052, B.partL + (size_t)t * ATTN_PART_ROW, ap, unused, al.a[t]);
        attn_prep(ap, s);
      }
      al.n = T;
      qsa_select_onepass(QsOnePass{ctl, B.iqq, ck, B.selL, B.opws, qsa_onepass_ld(cfg_.max_seq), T, cfg_.max_seq}, s);
      attn_decode_lanes(al, s);
    } else if (attn_lanes_ && T >= 2 && T <= ATTN_LANES && !sel_needs_long()) {
      // Speed hunt (attention lanes): the T prep launches stay in stream order (row t's compressed key reads the raw keys of the rows before it); select / split /
      // combine of row t read only cache rows and compressed blocks at or below position t, which the later preps do not write, so the T rows share one launch per
      // phase after the last prep (lane = row, own selection / partial scratch). Per row bitwise the per-row launches below. Short-select variant only.
      SelLanes slv{};
      AttnLanes al{};
      for (int t = 0; t < T; ++t) {
        AttnPrepArgs ap;
        row_args(t, B.selL + (size_t)t * 2052, B.partL + (size_t)t * ATTN_PART_ROW, ap, slv.a[t], al.a[t]);
        attn_prep(ap, s);
      }
      slv.n = al.n = T;
      qsa_select_lanes(slv, s);
      attn_decode_lanes(al, s);
    } else {
      for (int t = 0; t < T; ++t) {  // the T = 1 attention kernels, row by row in stream order (row t reads the cache rows written by rows < t)
        AttnPrepArgs ap;
        SelArgs sa;
        AttnArgs aa;
        row_args(t, B.sel, B.attn_part, ap, sa, aa);
        attn_prep(ap, s);
        qsa_select(sa, s);
        attn_decode(aa, s);
      }
    }
  PROF("qsa_attn");
    RGemvParams o = base();
    o.K = 4096;
    o.x = B.ao;
    o.xstride = 4096;
    if (!mtp && !tc_rows_on()) {  // TC1: the TC path makes the MXFP8 codes of the raw rows itself. MXFP8 o_proj: the activation qdq once per row, not once per CTA (the drafter's o_proj is BF16 and takes the raw rows)
      rquant_rows(B.ao, 4096, B.oq, T, 4096, s);
      o.xq = B.oq;
    }
    o.nseg = 1;
    o.seg[0] = rseg(d8 ? dq_.o : q.o, EPI_COMBINE, B.attn_out, H);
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
  hm.bi2 = nullptr;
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
  } else if (dq_.exp4) {  // DQ: NVFP4 weight-only drafter experts
    ma.fp4_experts = true;
    ma.w13 = dq_.w13.as<uint8_t>();
    ma.s13 = dq_.s13.as<uint8_t>();
    ma.w2 = dq_.w2.as<uint8_t>();
    ma.s2 = dq_.s2.as<uint8_t>();
    ma.qs = dq_.qs.as<float>();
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
  PROF("moe_topk_union");
  rmoe_gate_up(ma, s);
  PROF("moe_gate_up");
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
  e.seg[0] = rseg(dq_.dense8 ? dq_.fc_e : mw.fc_embedding, EPI_STORE, B.ee, H);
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
    h.seg[0] = rseg(dq_.dense8 ? dq_.fc_h : mw.fc_hidden, EPI_STORE, B.hh + st * H, H4);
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

// NOTE (S2): Engine::df_launch_verify (dflash_q4m.cpp) is a duplicate of this function with the DFlash taps, context step and drafter added; a change here must
// be made there too (the gate s2_gates.py exact and the Q5 G3 gate with DGXI_SPEC_DRAFTER=dflash catch a divergence).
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
  const int nblk = scr_cur_ ? scr_verify(g, s, T) : rgemv(g, s);  // SH2: screened lm_head (graph key bit 15 (32768))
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
    if (spec_m1_on(S)) {
      sa.q = S.qtok;
      sa.qstride = VOCAB;
    }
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
  lh.seg[0].rows = S.nd;  // draft vocabulary: the first S.nd rows of the lm_head, or of its ordered copy (set_draft_order)
  if (dv_on(S.nd)) dq_head_seg(lh.seg[0], S.nd, false);
  rfinish(lh);
  rgemv(lh, s);
  if (spec_m1_on(S)) {
    DraftSampArgs da{};
    da.s = S.dev;
    da.logits = S.mlogits;
    da.mode = 0;
    da.nv = S.nd;
    da.map = dv_map(S.nd);
    da.sp = S.samp;
    da.counts = S.counts;
    da.pbits = S.pbits;
    da.scr = S.scr;
    da.q = S.qtok;
    da.qstride = VOCAB;
    draft_sample(da, s);
  } else {
    draft_pick(S.dev, S.mlogits, 0, S.nd, dv_map(S.nd), s);
  }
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
  lh.seg[0].rows = S.nd;  // draft vocabulary: the first S.nd rows of the lm_head, or of its ordered copy (set_draft_order)
  if (dv_on(S.nd)) dq_head_seg(lh.seg[0], S.nd, false);
  rfinish(lh);
  rgemv(lh, s);
  if (spec_m1_on(S)) {
    DraftSampArgs da{};
    da.s = S.dev;
    da.logits = S.mlogits;
    da.mode = 1;
    da.nv = S.nd;
    da.map = dv_map(S.nd);
    da.sp = S.samp;
    da.counts = S.counts;
    da.pbits = S.pbits;
    da.scr = S.scr;
    da.q = S.qtok;
    da.qstride = VOCAB;
    draft_sample(da, s);
  } else {
    draft_pick(S.dev, S.mlogits, 1, S.nd, dv_map(S.nd), s);
  }
}

void Engine::spec_run_graph(int key, bool graph, void (Engine::*launch)(int), int arg) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  if (!graph) {
    (this->*launch)(arg);
    return;
  }
  if (scr_cur_) key |= 1 << 15;  // SH2: the screened-head variant of the graph
  if (qsa_onepass_on()) key |= 1 << 22;  // QS: the one-pass select variant of the graph (keys stay below 2^22)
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
    CUDA_CHECK(cudaStreamBeginCapture(f.s, cudaStreamCaptureModeThreadLocal));
    try {
      (this->*launch)(arg);
    } catch (...) {
      cudaStreamEndCapture(f.s, &g);
      throw;
    }
    CUDA_CHECK(cudaStreamEndCapture(f.s, &g));
    static const bool glog = std::getenv("DGXI_GRAPH_LOG") != nullptr;  // A2 debug: one line per captured spec graph (to see that warm-up captured every key)
    if (glog) std::fprintf(stderr, "dgxi: spec graph captured key=%d slot=%d\n", key, cur_);
    cudaGraphExec_t e;
    { const cudaError_t ie_ = cudaGraphInstantiate(&e, g, 0); if (ie_ != cudaSuccess) { cudaGraphDestroy(g); CUDA_CHECK(ie_); } }  // review 3 (q10 H12): no leaked cudaGraph_t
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

// Q9: spec_begin is split in three resumable parts so that the Runner can interleave the chunks of a long prefill with decode rounds of other slots:
// pf_start (checks, reset / resume), pf_step (one prefill chunk of the main model + the drafter), pf_finish (first token, drafter state, device block).
// The per-prompt locals live in SlotX::Run of the bound slot. spec_begin = pf_start, pf_step until done, pf_finish: the same code and order as before.
void Engine::pf_start(const std::vector<int64_t>& prompt, const SpecOpts& o) {
  spec_alloc();
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  const auto t0 = clk::now();
  const int T = (int)prompt.size();
  if (T < 2) throw std::runtime_error("spec_begin: the prompt needs at least 2 tokens");
  if (T + o.max_new + 16 > live_cap()) throw std::runtime_error("spec_begin: prompt + max_new + margin exceeds max_seq");
  if (o.k > 7) throw std::runtime_error("spec_begin: k <= 7");
  if (o.stop.size() > 16) throw std::runtime_error("spec_begin: at most 16 stop ids");
  S.o = o;
  S.nd = o.draft_vocab > 0 ? std::min(o.draft_vocab, VOCAB) : VOCAB;
  S.active = true;
  S.done = false;
  S.fatal = false;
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
  // phase V: the mRoPE positions of this prompt on the bound slot (cleared for a text-only prompt)
  if (o.images && !o.images->empty()) {
    if (!mtp_pf_fast_) {
      S.active = false;
      throw std::runtime_error("spec_begin: image prompts need the fast drafter prefill");
    }
    try {
      vis_seq_set(*o.images, T);
    } catch (...) {
      S.active = false;
      throw;
    }
  } else {
    vis_seq_clear();
  }
  fast_set_pdl(o.pdl);
  f.pdl = o.pdl;
  mtp_pf_begin_stats();
  // ---- S2 (DFlash2) begin: greedy, solo, cold requests that ask for it draft with the DFlash2 block drafter; the prefill then copies the tap rows (df_prefill_tap)
  S.df = false;
  S.pld.reset();  // PLD1
  S.pld_noq = false;
  df_ptap_ = false;
  df_ring_hash_ = 0;  // S4 (review F3): a request without DFlash reports no stale ring hash
  // S3: sampled requests (temperature > 0) draft with DFlash2 too (drafts drawn from q, rejection against q); temperature 0 with penalties stays on MTP;
  // opt-in (S3 review): DGXI_DF_SAMPLED=1 lets sampled requests draft with DFlash2; default keeps them on MTP (S3 speed gate missed on agent turns)
  static const bool df_sampled_ok = std::getenv("DGXI_DF_SAMPLED") && std::string(std::getenv("DGXI_DF_SAMPLED")) == "1";
  const bool df_pen = o.sample && (o.sp.repetition_penalty != 1.f || o.sp.presence_penalty != 0.f || o.sp.frequency_penalty != 0.f);
  const bool df_samp_req = o.sample && o.sp.temperature > 0.f;
  // S4: a request restored from the prefix cache (resume > 0) drafts with DFlash when the entry carries the drafter ring (o.df_ring), else MTP
  if (o.drafter == 1 && (o.resume == 0 || o.df_ring) && !(df_pen && !df_samp_req) && (!df_samp_req || df_sampled_ok)) {
    // never loads (the drafter is loaded at startup, df_autoload): a missing drafter or a busy owner means MTP. One DFlash sequence per engine (df_owner_slot_).
    if (!df_) {
      static bool warned = false;
      if (!warned) {
        warned = true;
        std::fprintf(stderr, "dgxi: DFlash2 drafter requested but not loaded; requests use the MTP drafter\n");
      }
    } else if (!df_owner_busy()) {
      S.df = true;
      df_owner_slot_ = cur_;
      S.df_k = o.k > 0 ? std::min(o.k, 7) : (df_adapt_kq(o) > 0 ? df_adapt_kq(o) : 3);  // A2: the query width of an adaptive request
      if (o.resume > 0) df_ring_restore(*o.df_ring);  // S4
    }
  }
  // ---- S2 end
  SpecRun& R = S.run;
  R = SpecRun();
  S.o.df_ring = nullptr;  // S4: only pf_start reads it
  R.df_done = S.df ? o.resume : 0;  // S4: a restored ring covers [resume - 2048, resume)
  R.prompt = prompt;
  R.T = T;
  R.CH = CH;
  R.c0 = o.resume;
  R.started = true;
  R.fast_mtp = mtp_pf_fast_;  // Q8
  R.t0 = t0;
}

int Engine::pf_rows_left() {
  if (!spec_) return 0;
  const SpecRun& R = spec_->run;
  return R.started ? std::max(0, R.T - R.c0) : 0;
}

// Q9b: rows of the prefill step that starts at row c0 (a multiple of CH): up to compute_chunk rows, but never across a row where the Runner's snapshot hook
// (next_stop) or snap_at acts, so every snapshot is taken at the top of a step, as with 1024-row steps.
static int pf_step_rows(const Engine::SpecOpts& o, int T, int CH, int c0) {
  const int CC = std::max(CH, o.compute_chunk / CH * CH);
  int n = std::min(CC, T - c0);
  int stop = std::numeric_limits<int>::max();
  if (o.snap_at > c0) stop = std::min(stop, o.snap_at);
  if (o.on_boundary && o.next_stop) stop = std::min(stop, o.next_stop(c0));
  if (stop > c0 && stop - c0 < n) n = stop - c0;
  return n;
}

int Engine::pf_pos() const { return spec_ && spec_->run.started ? spec_->run.c0 : 0; }

bool Engine::pf_step() {
  if (pf_step_begin()) return true;
  pf_step_layers(c_.n_layers);
  return pf_step_end();
}

bool Engine::pf_step_begin() {
  SpecCtx& S = *spec_;
  const SpecOpts& o = S.o;
  SpecRun& R = S.run;
  if (!R.started) throw std::runtime_error("pf_step: call pf_start first");
  if (R.c0 >= R.T) return true;
  if (R.in_step) throw std::runtime_error("pf_step_begin: a step is already in flight");
  const std::vector<int64_t>& prompt = R.prompt;
  const int T = R.T, CH = R.CH, c0 = R.c0;
  if (o.cancel && o.cancel->load()) {
    S.active = false;
    pf_abort();
    throw SpecCancelled();
  }
  if (o.snap_at > 0 && c0 == o.snap_at && c0 > o.resume) {  // chunk boundary: the state here is that of a cold run's prefill at this position
    snapshot();
    snap_taken_ = true;
  }
  // ---- Q8 (multi-entry prefix cache, session.cpp): chunk-boundary snapshot hook and copy-on-write hook; both empty outside the serving Runner
  if (o.on_boundary && c0 > o.resume) o.on_boundary(c0);
  const int n = pf_step_rows(o, T, CH, c0);
  if (o.pre_write) o.pre_write(c0, c0 + n);
  // ---- end Q8
  R.sub.assign(prompt.begin() + c0, prompt.begin() + c0 + n);
  R.tmain = clk::now();
  // prefill(sub, -1, n, ...) of the earlier code, in parts
  if (pos_ + n > live_cap()) throw std::runtime_error("prefill: max_seq exceeded (" + std::to_string(pos_ + n) + " > " + std::to_string(live_cap()) + ")");
  pf_ctx(n);
  for (int L = 0; L < c_.n_layers; ++L)
    if (!w_.layers[L].loaded) throw std::runtime_error("prefill: all layers must be loaded");
  if (!w_.ple.loaded) throw std::runtime_error("prefill: PLE must be loaded");
  if (ple_) ple_clear_err();
  pf_chunk_begin(R.sub, 0, n, n);  // review 2 (q10 M1): the current chunk's reads are queued BEFORE the read-ahead of the next one (it used to queue behind it)
  vis_inject(const_cast<bf16*>(pf_handle().X), pos_, n, 0);  // phase V: the image rows of the chunk take the vision features (no-op for text)
  if (ple_ && c0 + n < T) {  // PLE offload: the chunk after this one is gathered while this one computes
    const int64_t cx[2] = {c0 + n >= 2 ? prompt[c0 + n - 2] : (int64_t)ple_ctx_[1], prompt[c0 + n - 1]};
    // PF1: the read-ahead costs 2 - 25 ms of host time (id hashing, the sidecar prefetch, the gather job); issued here it leaves the GPU idle right after the embedding.
    // Deferred, it runs after the first layers of the step are queued (same chunk, same buffers: pf_ple of layer 2 pops this chunk's job and the next job takes the other buffer).
    static const bool defer = std::getenv("DGXI_PF_DEFER_AHEAD") && std::string(std::getenv("DGXI_PF_DEFER_AHEAD")) == "1";
    if (defer) {
      R.ahead_pend = true;
      R.ahead_from = (size_t)(c0 + n);
      R.ahead_n = pf_step_rows(o, T, CH, c0 + n);
      R.ahead_cx[0] = cx[0];
      R.ahead_cx[1] = cx[1];
    } else {
      ple_pf_ahead(prompt, (size_t)(c0 + n), pf_step_rows(o, T, CH, c0 + n), cx);
    }
  }
  R.sn = n;
  R.sL = 0;
  R.in_step = true;
  return false;
}

bool Engine::pf_step_layers(int k) {
  SpecRun& R = spec_->run;
  if (!R.in_step) throw std::runtime_error("pf_step_layers: no step in flight");
  df_ptap_ = spec_->df;  // S2: the tap hook follows the bound slot (another slot's prefill step or a decode round may run between slices)
  const bool done = pf_chunk_layers(R.sub, pos_, R.sn, R.sL, k);
  if (R.ahead_pend && R.sL >= c_.ple_layer + 1) {  // PF1: the PLE layer of this step is queued, the next chunk's read-ahead can start
    R.ahead_pend = false;
    ple_pf_ahead(R.prompt, R.ahead_from, R.ahead_n, R.ahead_cx);
  }
  return done;
}

bool Engine::pf_step_end() {
  SpecCtx& S = *spec_;
  SpecRun& R = S.run;
  if (!R.in_step) throw std::runtime_error("pf_step_end: no step in flight");
  if (R.sL < c_.n_layers) throw std::runtime_error("pf_step_end: layers are missing");
  df_ptap_ = false;  // S2
  const int T = R.T, c0 = R.c0, n = R.sn;
  const std::vector<int64_t>& prompt = R.prompt;
  std::vector<uint16_t> smp, x2;
  std::vector<uint16_t>& hid = R.shid;
  std::vector<uint16_t>& x4 = R.sx4;
  const bool fast_mtp = R.fast_mtp;
  const bool last = c0 + n == T;
  const int m = last ? n - 1 : n;  // the last prompt row pairs with the first generated token
  // Q8: with the fast drafter prefill the pre-mixer state of the chunk stays on the device (only the last row is read back); the drafter chunk
  // runs right after the main chunk (pf_q4m_mtp.cpp). Otherwise the Q5 path: the whole chunk to the host, reference mtp_forward.
  const auto t_end0 = clk::now();
  pf_chunk_tail(n, fast_mtp ? 1 : n, hid, x4);
  pos_ += n;
  const double ms_main = ms_since(R.tmain);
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
    R.hid_last.assign(hid.end() - H, hid.end());
    R.x4_last.assign(x4.end() - H4, x4.end());
  }
  R.c0 = c0 + n;
  bstats_.pf_steps += 1;
  bstats_.pf_rows += n;
  bstats_.pf_step_ms += ms_since(R.tmain);
  bstats_.pf_end_ms += ms_since(t_end0);
  R.in_step = false;
  R.sub.clear();
  hid.clear();
  x4.clear();
  return R.c0 >= T;
}

int32_t Engine::pf_finish() {
  const auto t_fin0 = clk::now();
  struct FinTimer {
    Engine::BatchStats& b;
    clk::time_point t;
    ~FinTimer() {
      b.pf_finishes += 1;
      b.pf_finish_ms += std::chrono::duration<double, std::milli>(clk::now() - t).count();
    }
  } fin_timer{bstats_, t_fin0};
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  const SpecOpts& o = S.o;
  SpecRun& R = S.run;
  if (!R.started || R.c0 < R.T) throw std::runtime_error("pf_finish: the prefill is not complete");
  const std::vector<int64_t>& prompt = R.prompt;
  const int T = R.T;
  std::vector<uint16_t> smp, x2;
  const std::vector<uint16_t>& hid_last = R.hid_last;
  const std::vector<uint16_t>& x4_last = R.x4_last;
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
  const bool dvo = dv_on(S.nd);  // ordered draft vocabulary: position i is token dv_ids_[i] (ties go to the lowest position, as in draft_pick)
  for (int i = 0; i < S.nd; ++i) {
    const int id = dvo ? dv_ids_[i] : i;
    uint32_t u = (uint32_t)lg[id] << 16;
    std::memcpy(&lf[i], &u, 4);
    if (lf[i] > best) {
      best = lf[i];
      d0 = id;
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
    vis_ck_build(mc.raw.as<bf16>(), nb, w_.mtp.layer.qsa.ik_norm.as<bf16>(), S.mck.as<bf16>(), f.s);
  }
  CUDA_CHECK(cudaMemcpyAsync(S.mx2, x2.data() + 0, (size_t)H4 * 2, cudaMemcpyHostToDevice, f.s));
  SpecDev h{};
  h.tok = tok0;
  h.pos = T;
  h.pad = vis_rope_off();  // phase V
  h.par = 0;
  h.c = 0;
  h.ple_ctx[0] = ple_ctx_[0];
  h.ple_ctx[1] = ple_ctx_[1];
  h.max_new = o.max_new;
  h.gen = 1;
  h.n_stop = (int)o.stop.size();
  h.max_seq = live_cap();
  for (size_t i = 0; i < o.stop.size(); ++i) h.stop[i] = o.stop[i];
  h.conf_tau = o.tau > 0 ? o.tau : 0.f;
  h.draft[0] = d0;
  h.conf[0] = (float)(1.0 / sum);
  h.n_prod = 1;
  h.mpos = T;
  h.act = 1;
  CUDA_CHECK(cudaMemcpyAsync(S.dev, &h, sizeof h, cudaMemcpyHostToDevice, f.s));
  if (spec_m1_on(S)) {  // M1: the first draft is drawn from q (the drafter's logits over the draft vocabulary, positions), q kept for the verify
    std::vector<uint16_t> lgp(S.nd);
    for (int i = 0; i < S.nd; ++i) lgp[i] = lg[dvo ? dv_ids_[i] : i];
    CUDA_CHECK(cudaMemcpyAsync(S.mlogits, lgp.data(), (size_t)S.nd * 2, cudaMemcpyHostToDevice, f.s));
    CUDA_CHECK(cudaMemsetAsync(S.qtok, 0, (size_t)8 * VOCAB * 4, f.s));
    DraftSampArgs da{};
    da.s = S.dev;
    da.logits = S.mlogits;
    da.mode = 0;
    da.nv = S.nd;
    da.map = dv_map(S.nd);
    da.sp = S.samp;
    da.counts = S.counts;
    da.pbits = S.pbits;
    da.scr = S.scr;
    da.q = S.qtok;
    da.qstride = VOCAB;
    draft_sample(da, f.s);
    CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
    CUDA_CHECK(cudaStreamSynchronize(f.s));
    h.draft[0] = S.host->draft[0];
    h.conf[0] = S.host->conf[0];
    h.n_prod = S.host->n_prod;
  }
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  S.last = h;
  const bool stops = std::find(o.stop.begin(), o.stop.end(), tok0) != o.stop.end();
  S.done = stops || o.max_new <= 1;
  S.K_next = o.k > 0 ? o.k : 2;
  S.T_next = 2;
  S.ms_begin = ms_since(R.t0);
  if (ple_) ple_pf_reset();  // PLE offload
  S.pld_noq = false;
  S.pst = PldMtpSt();  // PLD2
  if (S.df && !S.sampling && pld_cfg().on) S.pld = std::make_unique<PldLive>(prompt, tok0);  // PLD1: the index is built from the request's prompt tokens (a restored request too)
  else if (!S.df && pld_cfg().mtp && !spec_m1_on(S)) S.pld = std::make_unique<PldLive>(prompt, tok0);  // PLD2: an MTP request without M1 (sampled, greedy-with-penalties, --drafter mtp)
  R.started = false;
  R.hid_last.clear();
  R.x4_last.clear();
  R.prompt.clear();
  R.prompt.shrink_to_fit();
  if (S.df) df_first_draft();  // S2: the first draft comes from the DFlash2 drafter (context step over the prompt taps, one query block)
  return tok0;
}

void Engine::pf_abort() {
  df_ptap_ = false;  // S2
  if (spec_) {
    spec_->df = false;
    spec_->pld.reset();  // PLD1
    spec_->pld_noq = false;
    if (df_owner_slot_ == cur_) df_owner_slot_ = -1;
  }
  if (ple_) ple_pf_reset();  // PLE offload: the chunks staged ahead are dropped
  if (spec_) spec_->run = SpecRun();
}

int32_t Engine::spec_begin(const std::vector<int64_t>& prompt, const SpecOpts& o) {
  pf_start(prompt, o);
  try {
    while (!pf_step()) {
    }
    return pf_finish();
  } catch (...) {
    pf_abort();
    throw;
  }
}

bool Engine::spec_done() const { return spec_ && spec_->done; }

std::vector<int32_t> Engine::spec_cycle() {
  if (!spec_ || !spec_->active) throw std::runtime_error("spec_cycle: call spec_begin first");
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  if (S.done) return {};
  if (S.df) return df_cycle();  // S2 (DFlash2): the whole cycle is dflash_q4m.cpp's
  if (S.fatal) throw std::runtime_error("spec_cycle: a staged-row check failed in an earlier cycle of this sequence; its state is desynchronised (start it again)");
  const SpecOpts& o = S.o;
  const auto t0 = clk::now();
  if (S.last.pos + 10 > live_cap()) throw std::runtime_error("spec_cycle: no room left in the sequence");
  const int Kt = std::max(1, std::min(S.K_next, 7));
  // ---- PLD2 (DGXI_PLD_MTP=1; plan docs/qwen4_pld2_plan.md): the lookup of PLD1 runs here, after the previous cycle's sync (no new sync). On a hit its m drafts replace the MTP drafts of this
  // cycle (one stream-ordered pinned H2D copy) and the existing MTP verify graph runs at T = 1 + m. With M1 off the MTP drafts are argmax (deterministic) and the sampled verify applies the
  // one-hot rule to every row, so a PLD row is verified exactly like an MTP row. M1-on sequences never run PLD (their verify needs a q row per draft).
  int pm = 0;
  int32_t pd[8] = {0};
  if (!spec_m1_on(S)) {
    const PldCfg& pc = pld_cfg();
    const int pf = spec_pld_force_.exchange(0, std::memory_order_relaxed);  // warm-up seam (one shot)
    if (pf > 0) {
      pm = std::min(pf, 7);
      for (int i = 0; i < pm; ++i) pd[i] = S.last.tok;  // junk drafts: the target verifies
    } else if (pc.mtp && S.pld) {
      PldCfg pcm = pc;
      pcm.minlen = pc.mtp_minlen;
      int Lh = 0;
      pm = S.pld->plan(pcm, pd, &Lh);
      if (pm > 0 && Lh < 12) pm = std::min(pm, pc.mtp_lowm);
      pm = std::min(pm, std::max(0, S.last.max_new - S.last.gen - 1));  // drafts beyond the tokens still to be emitted can only be cut off
    }
  }
  // ---- PC (DGXI_PLD_MTP_SKIPCHAIN): bookkeeping of the history-only predictor, and the stand-alone chain launch when the previous PLD cycle left its chain steps out and this cycle is not PLD.
  // The skipped chain would have run right after that cycle's verify graph on exactly this device state, so after the flush every draft, n_prod and T_next equal the unskipped run's (exact).
  if (S.pst.ev_ncyc == S.n_cycles && S.pst.ev_slot == cur_) {
    (pm > 0 ? S.pst.pp : S.pst.pt)[S.pst.ev_ctx] += 1;
    S.pst.ev_ncyc = -1;
  }
  if (S.pst.sk_ncyc >= 0) {
    const bool valid = S.pst.sk_ncyc == S.n_cycles && S.pst.sk_slot == cur_;
    S.pst.sk_ncyc = -1;
    if (valid && pm == 0 && Kt > 1) {
      const bool shortp2 = sel_short_ && cfg_.max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB && S.last.pos + 24 < 65536;
      const int vb2 = shortp2 ? 256 : 0;
      SelLongGuard sel_guard2(!shortp2);
      if (ple_) ple_early_issue(S.dev, 0, f.s);
      for (int i = 1; i < Kt; ++i) {
        spec_run_graph(100 + vb2, o.graph, &Engine::spec_launch_chain, 0);
        if (ple_) ple_early_issue(S.dev, i, f.s);
      }
      CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
      if (ple_) ple_early_poll(Kt);
      CUDA_CHECK(cudaStreamSynchronize(f.s));
      S.last = *S.host;
      S.T_next = 1 + gate_n(S.last, std::min(S.last.n_prod, S.K_next), o.tau > 0 ? o.tau : 0.0);
      S.pst.sk_flush += 1;
    }
  }
  const int T = pm > 0 ? 1 + pm : std::max(2, std::min(S.T_next, 8));
  const SpecDev before = S.last;
  // predicted continuation: only history (counts of earlier PLD -> PLD / PLD -> other transitions of this request); break-even is about 0.3 (chain 1.4 ms against a flush's extra sync)
  const int pctx = S.pst.prev_pld ? 1 : 0;
  const bool skipc = pm > 0 && Kt > 1 && pld_cfg().skipchain && 10 * (S.pst.pp[pctx] + 1) >= 3 * (S.pst.pp[pctx] + S.pst.pt[pctx] + 2);
  if (pm > 0) {
    std::memcpy(S.pcfg + 4, pd, (size_t)pm * 4);
    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(S.dev) + offsetof(SpecDev, draft), S.pcfg + 4, (size_t)pm * 4, cudaMemcpyHostToDevice, f.s));
  }
  const float tau = o.tau > 0 ? o.tau : 0.f;
  std::memcpy(S.pcfg, &tau, 4);
  CUDA_CHECK(cudaMemcpyAsync(&S.dev->conf_tau, S.pcfg, 4, cudaMemcpyHostToDevice, f.s));
  if (ple_) ple_vr_arm();  // PLE offload: late staging, the graph is launched first and the rows follow (host state: pending token, its context, the drafts)
  // Q9b: a sequence below 64K rows needs no long-select kernels (they return at once): its graphs are captured without them
  const bool shortp = sel_short_ && cfg_.max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB && S.last.pos + 24 < 65536;
  const int vb = shortp ? 256 : 0;
  SelLongGuard sel_guard(!shortp);
  try {
    ScrScope scr_scope_(scr_cur_, scr_ok(S.o, S.sampling));  // SH2
    spec_run_graph(T + (S.sampling ? 32 : 0) + vb + (spec_m1_on(S) ? 1024 : 0), o.graph, &Engine::spec_launch_verify, T);
  } catch (...) {
    ple_release_late();  // review 3 (q10 M2): an eager launch that threw after layer 1 left a kernel spinning on the late-staging flag
    throw;
  }
  if (ple_) {
    SpecDev lastp = S.last;  // PLD2: the rows of this cycle are staged from the drafts it really consumes
    if (pm > 0) std::memcpy(lastp.draft, pd, (size_t)pm * 4);
    try {
      ple_spec_stage(lastp, T);  // this cycle's rows; the PLE kernel of layer 1 waits for them only if they are not there yet
      ple_verify_post_launch(T);
      ple_early_issue(S.dev, 0, f.s);  // early staging: the state after the verify graph (new pending token, first draft)
    } catch (...) {
      S.fatal = true;  // review 4 (H13): the verify graph is already launched and has changed the device state with rows that never arrived
      throw;
    }
  }
  for (int i = 1; i < Kt && !skipc; ++i) {
    spec_run_graph(100 + vb + (spec_m1_on(S) ? 1024 : 0), o.graph, &Engine::spec_launch_chain, 0);
    if (ple_) ple_early_issue(S.dev, i, f.s);
  }
  CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
  if (ple_) {
    ple_->enqueue_readback(f.s);  // the staged-row check flag rides along with the SpecDev copy
    ple_early_poll(Kt);           // reads of the next cycle's rows start while the verify / chain graphs still run
  }
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  if (ple_) {
    try {
      ple_consume_check();  // nothing of this cycle (tokens, state) is used when a staged-row check failed
    } catch (...) {
      S.fatal = true;
      throw;
    }
  }
  const SpecDev& d = *S.host;
  S.last = d;
  std::vector<int32_t> out(d.emit, d.emit + std::max(0, std::min(d.n_emit, 8)));
  S.done = d.done != 0;
  S.n_cycles += 1;
  S.n_tokens += (int64_t)out.size();
  S.n_rows += T;
  S.ms_cycles += ms_since(t0);
  if (pm > 0) {  // PC
    S.pst.ev_ncyc = S.n_cycles;
    S.pst.ev_ctx = pctx;
    S.pst.ev_slot = cur_;
    if (skipc && !S.done) {
      S.pst.sk_ncyc = S.n_cycles;
      S.pst.sk_slot = cur_;
      S.pst.sk_n += 1;
    }
  }
  S.pst.prev_pld = pm > 0;
  if (S.pld) S.pld->commit(out.data(), (int)out.size(), pm);  // PLD2: the history sees the tokens of every cycle type
  // PLD2: auto-K must not learn from PLD cycles. Their reached / accepted row counts (device counters, cumulative) go to the offsets, which the estimate below subtracts; a PLD cycle
  // leaves K_next unchanged (the hysteresis sees MTP cycles only).
  if (pm > 0) {
    for (int i = 0; i < 8; ++i) {
      S.pst.off_acc[i] += d.acc_pos[i] - before.acc_pos[i];
      S.pst.off_try[i] += d.try_pos[i] - before.try_pos[i];
    }
  } else {
    S.pst.mtp_cyc += 1;
    S.pst.kh[Kt] += 1;
  }
  // next cycle: drafts that exist (n_prod) limited by the target K, then the prefix-confidence gate
  if (o.k > 0) {
    S.K_next = o.k;
  } else if (pm > 0) {
    // PLD cycle: K_next stays
  } else {  // auto-K: maximise E[tokens](K) / cycle_ms(K) with the measured conditional acceptance per draft position (priors from the Q5 measurements)
    const AutoKModel& am = autok_model();
    const double kW = 6.0;
    const double lm = 4.35 * (double)S.nd / (double)VOCAB;  // one drafter lm_head over the draft vocabulary (ms)
    const double step = am.row + am.chain + lm;             // one more draft: verify row + chain step
    const double base = am.base + (S.sampling ? am.samp : 0.0);
    double best = -1, prod = 1.0, e = 1.0;
    int bk = 1;
    double sc[8] = {0};
    for (int k = 1; k <= 5; ++k) {
      const double al = (d.acc_pos[k - 1] - S.pst.off_acc[k - 1] + kW * am.prior[k - 1]) / (d.try_pos[k - 1] - S.pst.off_try[k - 1] + kW);
      prod *= al;
      e += prod;
      sc[k] = e / (base + lm + (double)k * step);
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

void Engine::pld_release() {
  if (spec_) {
    spec_->pld.reset();
    spec_->pld_noq = false;
  }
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
  r["df"] = S.df ? 1.0 : 0.0;  // S4: the sequence drafts with DFlash2 now
  if (S.pld) {  // PLD1: counters of the bound request
    r["pld_cyc"] = (double)S.pld->cyc();
    r["pld_acc"] = (double)S.pld->acc();
    r["pld_full"] = (double)S.pld->full();
    r["pld_zero"] = (double)S.pld->zero();
    r["pld_flush"] = (double)S.pld->flush();
    r["pld_trans"] = (double)S.pld->trans();
  }
  r["pc_skip"] = (double)S.pst.sk_n;  // PC: chains skipped / stand-alone chain launches / PLD -> PLD, PLD -> other transitions
  r["pc_flush"] = (double)S.pst.sk_flush;
  r["pc_pp"] = (double)(S.pst.pp[0] + S.pst.pp[1]);
  r["pc_pt"] = (double)(S.pst.pt[0] + S.pst.pt[1]);
  r["mtp_cyc"] = (double)S.pst.mtp_cyc;  // PLD2: MTP cycles (no PLD) and their K histogram
  for (int k = 1; k <= 7; ++k) r["kh" + std::to_string(k)] = (double)S.pst.kh[k];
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
  h.pad = vis_rope_off();  // phase V
  h.par = 0;
  h.ple_ctx[0] = ple_ctx_[0];
  h.ple_ctx[1] = ple_ctx_[1];
  h.max_new = 1 << 30;
  h.gen = 1;
  h.max_seq = live_cap();
  for (int i = 1; i < T; ++i) h.draft[i - 1] = toks[i];
  h.n_prod = T - 1;
  h.force_c = force_c;
  h.mpos = pos_;
  h.act = 0;
  CUDA_CHECK(cudaMemcpy(S.dev, &h, sizeof h, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(S.mx2, 0, (size_t)H4 * 2));  // the drafter state is not under test
  S.sampling = false;
  S.df = false;  // S2
  if (ple_) {  // PLE offload (the seam's rows are known to the host): staged before the launch
    ple_vr_arm();
    ple_stage_verify(toks.data(), T, ple_ctx_);
  }
  spec_run_graph(T, graph, &Engine::spec_launch_verify, T);
  if (ple_) ple_verify_post_launch(T);
  CUDA_CHECK(cudaMemcpyAsync(S.host, S.dev, sizeof(SpecDev), cudaMemcpyDeviceToHost, f.s));
  logits.resize((size_t)T * VOCAB);
  x4.resize((size_t)T * H4);
  argmax.resize(T);
  CUDA_CHECK(cudaMemcpyAsync(logits.data(), S.logits, logits.size() * 2, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaMemcpyAsync(x4.data(), S.XF, x4.size() * 2, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaMemcpyAsync(argmax.data(), S.am_tok, (size_t)T * 4, cudaMemcpyDeviceToHost, f.s));
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  if (ple_) ple_check_now();  // PLE offload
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
  vis_ck_build(mc.raw.as<bf16>(), pos0 / IDX_G, w_.mtp.layer.qsa.ik_norm.as<bf16>(), S.mck.as<bf16>(), f.s);
  std::vector<FastCtl> hc(T);
  for (int t = 0; t < T; ++t) {
    hc[t] = FastCtl{};
    hc[t].tok = ids[t];
    hc[t].pos = pos0 + t;
    hc[t].pad = vis_rope_off();  // phase V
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
  if (w_.ple.staged) throw std::runtime_error("spec_profile: not available with ngram_mode 2 (its passes re-run rows that were not staged)");
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  std::map<std::string, double> r;
  const bool pdl0 = f.pdl;
  fast_set_pdl(false);
  g_ps = f.s;
  struct Restore {  // review 3 (q10 H12): a throw inside the loop must not leave g_prof set / PDL off / ~200 events behind
    std::function<void()> fn;
    ~Restore() { fn(); }
  } restore{[&] {
    g_prof = false;
    for (auto& p : g_pev) cudaEventDestroy(p.second);
    g_pev.clear();
    fast_set_pdl(pdl0);
  }};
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

// ---------------------------------------------------------------------------------------------------------------------------------- DQ
// Drafter weight compression. Everything here changes proposals only (the target verifies every token), and only the MTP / DFlash drafter copies: the main model
// is untouched. The BF16 originals stay (prefill's fast MTP path, the reference path and the escape hatch read them).
namespace {
bool dq_env(const char* n) {
  const char* e = std::getenv(n);
  return e && *e && std::string(e) != "0";
}
Linear dq_fp8_linear(const DeviceBuffer& w, int N, int K) {
  Linear l;
  l.fmt = WFmt::MXFP8;
  l.a16 = true;
  l.N = N;
  l.K = K;
  l.w = DeviceBuffer::alloc((size_t)N * K);
  l.scale = DeviceBuffer::alloc((size_t)N * (K / 32));
  df_quantize(w.as<bf16>(), N, K, l.w.as<uint8_t>(), l.scale.as<uint8_t>(), 0);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  return l;
}
}  // namespace

void Engine::dq_init() {
  dq_head_mtp_ = dq_env("DGXI_MTP_HEAD_FP8");
  dq_head_df_ = dq_env("DGXI_DF_HEAD_FP8");  // both read before the early return: the DFlash head switch must not depend on the MTP being loaded
  if (!w_.mtp.loaded) return;
  DevMemTag tag("q4m.dq");
  const MtpW& mw = w_.mtp;
  const MoeW& m = mw.layer.moe;
  if (dq_env("DGXI_MTP_DENSE_FP8")) {
    const QsaW& q = mw.layer.qsa;
    if (q.q.fmt != WFmt::BF16 || mw.fc_embedding.fmt != WFmt::BF16) throw std::runtime_error("DGXI_MTP_DENSE_FP8: the drafter's dense weights are expected in BF16");
    dq_.fc_e = dq_fp8_linear(mw.fc_embedding.w, mw.fc_embedding.N, mw.fc_embedding.K);
    dq_.fc_h = dq_fp8_linear(mw.fc_hidden.w, mw.fc_hidden.N, mw.fc_hidden.K);
    dq_.q = dq_fp8_linear(q.q.w, q.q.N, q.q.K);
    dq_.k = dq_fp8_linear(q.k.w, q.k.N, q.k.K);
    dq_.v = dq_fp8_linear(q.v.w, q.v.N, q.v.K);
    dq_.o = dq_fp8_linear(q.o.w, q.o.N, q.o.K);
    dq_.dense8 = true;
  }
  if (dq_env("DGXI_MTP_EXP_FP4") && m.mtp_gate_up.ptr) {
    const int E = NE;
    dq_.w13 = DeviceBuffer::alloc((size_t)E * 1024 * 1024);
    dq_.s13 = DeviceBuffer::alloc((size_t)E * 1024 * 128);
    dq_.w2 = DeviceBuffer::alloc((size_t)E * 2048 * 256);
    dq_.s2 = DeviceBuffer::alloc((size_t)E * 2048 * 32);
    dq_.qs = DeviceBuffer::alloc((size_t)E * 4 * 4);
    CUDA_CHECK(cudaMemset(dq_.qs.ptr, 0, dq_.qs.bytes));
    rmoe_quant_fp4(m.mtp_gate_up.as<bf16>(), E, 1024L * 2048, dq_.w13.as<uint8_t>(), dq_.s13.as<uint8_t>(), dq_.qs.as<float>(), 1, 0);
    rmoe_quant_fp4(m.mtp_down.as<bf16>(), E, 2048L * 512, dq_.w2.as<uint8_t>(), dq_.s2.as<uint8_t>(), dq_.qs.as<float>(), 3, 0);
    dq_.exp4 = true;
  }
  if (dq_.dense8 || dq_.exp4 || dq_head_mtp_ || dq_head_df_)
    std::fprintf(stderr, "dgxi: DQ drafter compression: mtp dense fp8=%d experts fp4=%d mtp head fp8=%d dflash head fp8=%d\n", (int)dq_.dense8, (int)dq_.exp4, (int)dq_head_mtp_,
                 (int)dq_head_df_);
}

// e4m3 + ue8m0 copy of the ordered draft rows (built by set_draft_order when a head switch is on)
void Engine::dq_head_build() {
  dv_q_ = DeviceBuffer();
  dv_s_ = DeviceBuffer();
  if (!(dq_head_mtp_ || dq_head_df_) || dv_ids_.empty()) return;
  const long M = (long)dv_ids_.size();
  dv_q_ = DeviceBuffer::alloc((size_t)M * H);
  dv_s_ = DeviceBuffer::alloc((size_t)M * (H / 32));
  df_quantize(dv_w_.as<bf16>(), M, H, dv_q_.as<uint8_t>(), dv_s_.as<uint8_t>(), 0);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
}

void Engine::dq_head_seg(RSeg& g, int nd, bool df) const {
  if ((df ? dq_head_df_ : dq_head_mtp_) && dv_q_.ptr) {
    g.w = static_cast<const uint8_t*>(dv_q_.ptr);
    g.sc = static_cast<const uint8_t*>(dv_s_.ptr);
    g.fmt = GFMT_MXFP8;
    g.aq = 0;
    g.a16 = 1;
  } else {
    g.w = dv_rows(nd);
  }
}

void Engine::set_draft_order(const std::vector<int32_t>& ids) {
  if (spec_ && spec_->active) throw std::runtime_error("set_draft_order: a speculation is active");
  if (!slots_.empty()) throw std::runtime_error("set_draft_order: call it before slots_init (the slots keep captured graphs)");
  if (!ids.empty()) {
    if (!w_.lm_head.w.ptr || w_.lm_head.fmt != WFmt::BF16) throw std::runtime_error("set_draft_order: needs the bf16 lm_head");
    std::vector<uint8_t> seen((size_t)VOCAB, 0);
    for (int32_t t : ids) {
      if (t < 0 || t >= VOCAB || seen[(size_t)t]) throw std::runtime_error("set_draft_order: ids must be distinct and inside the vocabulary");
      seen[(size_t)t] = 1;
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  if (spec_) {  // the captured graphs carry the old pointers
    for (auto& kv : spec_->graphs) cudaGraphExecDestroy(kv.second);
    spec_->graphs.clear();
  }
  for (auto& kv : bgraphs_) cudaGraphExecDestroy(kv.second);
  bgraphs_.clear();
  dv_ids_.clear();
  dv_w_ = DeviceBuffer();
  dv_q_ = DeviceBuffer();  // DQ: the FP8 copy goes with the BF16 one (set_draft_order({}) frees both)
  dv_s_ = DeviceBuffer();
  dv_map_ = DeviceBuffer();
  if (ids.empty()) return;
  const size_t M = ids.size();
  DevMemTag tag("q4m.draft_order");
  dv_map_ = DeviceBuffer::alloc(M * 4);
  dv_w_ = DeviceBuffer::alloc(M * (size_t)H * 2);
  CUDA_CHECK(cudaMemcpy(dv_map_.ptr, ids.data(), M * 4, cudaMemcpyHostToDevice));
  gather_rows(w_.lm_head.w.as<bf16>(), static_cast<const int32_t*>(dv_map_.ptr), (int)M, dv_w_.as<bf16>(), nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  dv_ids_ = ids;
  dq_head_build();
}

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
  if (R < 1 || R > 8) throw std::runtime_error("sampler_test: 1..8 rows");  // review 4 (H6): one group of the sampler kernels (8 draft tokens, the 8-entry result rows of sout)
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

void Engine::spec_m1_seam(const SamplingParams& sp, const uint16_t* plog, const uint16_t* qlog, int L, int V, int nd, const int32_t* map, int K, int n_trials,
                           std::vector<uint64_t>& h1, std::vector<uint64_t>& h2, std::vector<uint64_t>& hc) {
  spec_alloc();
  const SampDev d = make_sampdev(sp, V, 0);
  if (!(sp.temperature > 0.f)) throw std::runtime_error("m1 seam: temperature must be > 0");
  CUDA_CHECK(cudaDeviceSynchronize());
  h1.assign(V, 0);
  h2.assign((size_t)V * V, 0);
  hc.assign(16, 0);
  m1_test(reinterpret_cast<const bf16*>(plog), reinterpret_cast<const bf16*>(qlog), L, V, nd, map, K, n_trials, d, reinterpret_cast<unsigned long long*>(h1.data()),
          reinterpret_cast<unsigned long long*>(h2.data()), reinterpret_cast<unsigned long long*>(hc.data()));
}

void Engine::pld_mtp_seam(const float* p, const float* q, const int32_t* dM, const int32_t* dP, const int32_t* mP, const int32_t* nM, int L, int V, int rule, int n_trials, uint64_t seed,
                          std::vector<uint64_t>& h1, std::vector<uint64_t>& h2, std::vector<uint64_t>& h23, std::vector<uint64_t>& hfirst, std::vector<uint64_t>& hsrc) {
  spec_alloc();
  cudaStream_t s = fast_->s;
  const size_t nt = (size_t)V * L;
  DeviceBuffer dp = DeviceBuffer::alloc((size_t)L * V * 4), dq = DeviceBuffer::alloc((size_t)L * V * 4), dm = DeviceBuffer::alloc(nt * 8 * 4), dpl = DeviceBuffer::alloc(nt * 8 * 4),
               dmp = DeviceBuffer::alloc(nt * 4), dnm = DeviceBuffer::alloc(nt * 4), d1 = DeviceBuffer::alloc((size_t)V * 8), d2 = DeviceBuffer::alloc((size_t)V * V * 8),
               d3 = DeviceBuffer::alloc((size_t)V * V * 8), df = DeviceBuffer::alloc((size_t)6 * V * 8), ds = DeviceBuffer::alloc(6 * 8);
  CUDA_CHECK(cudaMemcpyAsync(dp.ptr, p, (size_t)L * V * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dq.ptr, q, (size_t)L * V * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dm.ptr, dM, nt * 8 * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dpl.ptr, dP, nt * 8 * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dmp.ptr, mP, nt * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dnm.ptr, nM, nt * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemsetAsync(d1.ptr, 0, (size_t)V * 8, s));
  CUDA_CHECK(cudaMemsetAsync(d2.ptr, 0, (size_t)V * V * 8, s));
  CUDA_CHECK(cudaMemsetAsync(d3.ptr, 0, (size_t)V * V * 8, s));
  CUDA_CHECK(cudaMemsetAsync(df.ptr, 0, (size_t)6 * V * 8, s));
  CUDA_CHECK(cudaMemsetAsync(ds.ptr, 0, 6 * 8, s));
  pld_mtp_test(dp.as<float>(), dq.as<float>(), dm.as<int32_t>(), dpl.as<int32_t>(), dmp.as<int32_t>(), dnm.as<int32_t>(), V, L, rule, n_trials, seed, d1.as<unsigned long long>(),
               d2.as<unsigned long long>(), d3.as<unsigned long long>(), df.as<unsigned long long>(), ds.as<unsigned long long>(), s);
  h1.resize(V);
  h2.resize((size_t)V * V);
  h23.resize((size_t)V * V);
  hfirst.resize((size_t)6 * V);
  hsrc.resize(6);
  CUDA_CHECK(cudaMemcpyAsync(h1.data(), d1.ptr, (size_t)V * 8, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(h2.data(), d2.ptr, (size_t)V * V * 8, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(h23.data(), d3.ptr, (size_t)V * V * 8, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(hfirst.data(), df.ptr, (size_t)6 * V * 8, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(hsrc.data(), ds.ptr, 6 * 8, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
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
