// Q9 concurrency stage 2: batched speculative verify across sequences (docs/qwen4_concurrency_plan.md section 3).
//
// One cycle for R decoding slots, K = 1: every sequence contributes its pending token and one draft (2 rows), the rows are laid out sequence-major (R x 2 rows at K = 1; with the BR allocator up to the row budget: 8, or 16 with DGXI_TC_ROWS=1) and go through the row-parallel kernels together (HC, GEMV rows, router, union MoE, lm_head, the drafter's rows). The sequence-coupled pieces are
// launched per sequence on that sequence's state with row-offset pointers: PLE gate / conv (history), GDN conv + recurrence (conv history, S, S2, parity), the
// per-row attention (the slot's KV caches and compressed keys), accept, replay and commit, drafter control, first-draft pick. Every row kernel computes a row
// from that row's inputs only (docs/qwen4_profile.md, Q5 G1), so the rows of one sequence are bitwise those of its solo verify.
// The host loops below are the loops of spec.cpp (spec_launch_verify / spec_launch_layer_rows / spec_launch_mtp_rows) with the row range and the state
// pointers taken from the batch plan; they are captured into one CUDA graph per (slot mask, sampled mask).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/screen_head.hpp"  // SH2
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_ctx.hpp"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/tc_rows.hpp"  // TC1
#include "engine_q4m/spec_ctx.hpp"
#include "engine_q4m/ple_q4m_stage.hpp"  // PLE offload

namespace q4m {
namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

// ===== BR: batched row allocator (docs/qwen4_results.md "BR"; default OFF: DGXI_BATCH_ROWS=1). Per cycle each sequence of a batched cycle gets T_i rows (sum <= the row budget: 8, or 16 with DGXI_TC_ROWS=1): the
// 2 rows of K = 1 plus spare rows from a per-sequence policy: a PLD copy proposal (L >= DGXI_PLD_MTP_MINLEN, history only, M1 off) or the MTP chain (K = T - 1 drafts, produced by
// batched chain steps inside the graph). The choice uses only the histories and the per-sequence acceptance counters of earlier cycles (never the uniforms of the cycle), so the
// verify of every row stays the T = 1 step of that row (greedy == solo) and the sampled rule is the one-hot rule of PLD2 / the MTP (distribution-exact).
struct BrCfg {
  int on = 0, kmax = 3, pmax = 5;
  bool pld = true, warm = true;
  double rm = 2.6, rp = 2.4, margin = 1.03;  // ms per MTP row (verify row + its chain share), per PLD row; threshold factor on the tokens-per-ms of the cycle
};
const BrCfg& brc() {
  static const BrCfg c = [] {
    BrCfg k;
    if (const char* e = std::getenv("DGXI_BATCH_ROWS")) { k.on = std::atoi(e); if (k.on < 0 || k.on > 3) k.on = 0; }  // 1 = the policy, 2 = test seam: random (history-independent) row mixes, exactness stress
    if (const char* e = std::getenv("DGXI_BATCH_ROWS_KMAX")) k.kmax = std::max(1, std::min(3, std::atoi(e)));
    if (const char* e = std::getenv("DGXI_BATCH_ROWS_PMAX")) k.pmax = std::max(1, std::min(7, std::atoi(e)));
    if (const char* e = std::getenv("DGXI_BATCH_ROWS_PLD")) k.pld = std::atoi(e) != 0;
    if (const char* e = std::getenv("DGXI_BATCH_ROWS_WARM")) k.warm = std::atoi(e) != 0;
    if (tc_rows_on()) k.rm = 1.7, k.rp = 1.4;  // TC2: a row on the TC kernels costs about half (marginal verify row ~1.1-1.3 ms + the chain share)
    if (const char* e = std::getenv("DGXI_BATCH_ROWS_RM")) k.rm = std::atof(e);
    if (const char* e = std::getenv("DGXI_BATCH_ROWS_RP")) k.rp = std::atof(e);
    if (const char* e = std::getenv("DGXI_BATCH_ROWS_MARGIN")) k.margin = std::atof(e);
    return k;
  }();
  return c;
}
// DGXI_BATCH_ROWS_FILE is a BENCH-ONLY seam (A/B arms in one process); never set it in production. The mode is clamped to 0..3 (anything else means 0).
// Mode now: DGXI_BATCH_ROWS at start (0 off, 1 policy, 2 random-mix stress seam, 3 restricted policy); A/B seam for the benches: DGXI_BATCH_ROWS_FILE = a file whose first character (0 / 1 / 2) is re-read at most
// every 200 ms (so one server process can alternate the arms; the flag is read once per cycle).
int br_mode() {
  static const char* fe = std::getenv("DGXI_BATCH_ROWS_FILE");
  static int cur = brc().on;
  static clk::time_point last = clk::now() - std::chrono::seconds(10);
  if (fe && fe[0] && ms_since(last) > 200.0) {
    last = clk::now();
    if (FILE* f = std::fopen(fe, "r")) {
      const int ch = std::fgetc(f);
      std::fclose(f);
      if (ch >= '0' && ch <= '3') cur = ch - '0';
    }
  }
  return cur;
}
bool br_warm_wanted() {
  static const char* fe = std::getenv("DGXI_BATCH_ROWS_FILE");
  return brc().warm && (brc().on || (fe && fe[0]));
}
// NOTE: the BR state below (g_br, g_mctl_over, g_br_chk, g_br_pm, g_br_pd, g_br_pat) is process-global and assumes ONE Engine per process.
struct BrState {
  FastCtl* mctl1 = nullptr;  // chain controls of the batched chain steps [4]
  bf16* chx = nullptr;       // chain rows [4][H4]
  int32_t* pd = nullptr;     // pinned PLD drafts [4][8]
  long cyc = 0, seqcyc = 0, pld_seq = 0, pld_acc = 0, pld_drafts = 0, chain_cyc = 0, hist[9] = {0}, rowhist[17] = {0}, lazy_cap = 0;  // rowhist: batched cycles by total rows (TC2)
  double lazy_ms = 0;
} g_br;
const FastCtl* g_mctl_over = nullptr;  // the chain step's drafter controls (spec_launch_mtp_rows_b)
int g_br_chk[4] = {0, 0, 0, 0};        // chain steps after this cycle's first draft, per sequence of the plan (baked into the graph; the key carries them)
int g_br_pm[4] = {0, 0, 0, 0};         // PLD drafts of the plan (host copy for the PLE staging)
int32_t g_br_pd[4][8] = {{0}};
std::map<uint32_t, int> g_br_pat;      // (T, chain steps) pattern of the plan -> small id in the graph key (0 = every sequence at K = 1)
uint32_t br_pat(int n, const int* T, const int* chk) {
  uint32_t p = 0;
  for (int i = 0; i < n; ++i) p |= (uint32_t)(((T[i] - 2) & 7) | ((chk[i] & 3) << 3)) << (5 * i);
  return p;
}
int br_pat_id(uint32_t p) {
  if (!p) return 0;
  auto it = g_br_pat.find(p);
  if (it == g_br_pat.end()) it = g_br_pat.emplace(p, (int)g_br_pat.size() + 1).first;
  return it->second;
}
void br_bufs() {
  if (g_br.mctl1) return;
  CUDA_CHECK(cudaMalloc(&g_br.mctl1, sizeof(FastCtl) * 4));
  CUDA_CHECK(cudaMalloc(&g_br.chx, (size_t)4 * H4 * 2));
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&g_br.pd), 4 * 8 * 4, cudaHostAllocDefault));
}
struct BrIn {
  bool ext = true;  // the MTP chain may take rows beyond the baseline 2 (not M1, no confidence gate); PLD rows are not subject to it
  int n_prod = 1, pm = 0;
  double al[3] = {0.8, 0.68, 0.55}, pp = 0.82;
};
// Greedy row allocation: rows are added (best marginal accepted tokens per ms first) while the marginal gain per ms beats the tokens per ms of the cycle. cap[i] = most rows of i.
// MTP ladder: P_k = prod of the first k conditional acceptances; PLD ladder: p^k. Cycle time = base(n) + spare rows x row cost (measured: 26.1 / 33.0 / 40.7 ms for 2 / 3 / 4 sequences at K = 1).
// TC2: the cycle's row budget: 8 (the CUDA-core row kernels) or, with DGXI_TC_ROWS=1, 16 (two n8 tiles); DGXI_BATCH_ROWS_BUDGET lowers it (bench seam)
int br_budget() {
  static const int b = [] {
    int v = tc_rows_on() ? 16 : 8;
    if (const char* e = std::getenv("DGXI_BATCH_ROWS_BUDGET")) v = std::max(2, std::min(v, std::atoi(e)));
    return v;
  }();
  return b;
}
void br_alloc(int n, const BrIn* in, const int* cap, int* T, int mode) {
  static const double base_off[5] = {0, 20.2, 26.1, 33.0, 40.7};
  static const double base_tc[5] = {0, 23.3, 27.95, 33.96, 39.2};  // TC1 stage0 (K = 1 per sequence)
  const double* base_n = tc_rows_on() ? base_tc : base_off;
  const BrCfg& c = brc();
  auto P = [&](int i, int k) {
    if (in[i].pm > 0) return std::pow(in[i].pp, k);
    double q = 1;
    for (int j = 0; j < k && j < 3; ++j) q *= in[i].al[j];
    return q;
  };
  auto rc = [&](int i) { return in[i].pm > 0 ? c.rp : c.rm; };
  int rows = 0;
  for (int i = 0; i < n; ++i) {
    T[i] = 2;
    rows += 2;
  }
  if (mode == 2) {  // test seam: random mixes (host RNG, independent of every device value): rows are added to random sequences, each step stops with probability 1/6
    static uint64_t rs = 0x9e3779b97f4a7c15ull;
    auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (unsigned)(rs >> 33); };
    while (rows < br_budget() && rnd() % 6) {
      const int i = rnd() % n;
      if (T[i] < cap[i] && (in[i].ext || in[i].pm > 0)) ++T[i], ++rows;
    }
    return;
  }
  while (rows < br_budget()) {
    double E = 0, C = base_n[n];
    for (int i = 0; i < n; ++i) {
      E += 1;
      for (int k = 1; k < T[i]; ++k) E += P(i, k);
      C += (T[i] - 2) * rc(i);
    }
    int bi = -1;
    double bg = 0;
    for (int i = 0; i < n; ++i) {
      if (T[i] >= cap[i] || (!in[i].ext && in[i].pm == 0)) continue;
      const double g = P(i, T[i]) / rc(i);
      if (g > bg) bg = g, bi = i;
    }
    if (bi < 0 || bg <= c.margin * E / C) break;
    ++T[bi];
    ++rows;
  }
}
}  // namespace

void Engine::spec_launch_ple_rows_b(bf16* X) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  RowBufs& B = S.rb;
  const PleW& p = w_.ple;
  cudaStream_t s = f.s;
  const BPlan& P = bplan_;
  for (int t = 0; t < P.rows; ++t) {
    PleArgs pa{S.ctl + t, p.rows.as<uint8_t>(), p.scale, f.ple_mult.as<int64_t>(), f.ple_sizes.as<int64_t>(), f.ple_off.as<int64_t>(), c_.eos,
               B.ple_rows + (size_t)t * H, (ple_ && ple_->shadow()) ? static_cast<int64_t*>(ple_->sh_ids.ptr) + t * 16 : nullptr};
    if (p.staged) ple_lookup_dev_staged(pa, ple_->dev_late(ple_->vr, (int64_t)t * 16), s);  // PLE offload (disk): waits for the host's flag
    else ple_lookup_dev(pa, s);
  }
  RGemvParams g{};
  g.T = P.rows;
  g.K = 2048;
  g.x = B.ple_rows;
  g.xstride = 2048;
  g.nseg = 2;
  g.seg[0] = rseg(p.key, EPI_STORE, B.ple_key, H4);
  g.seg[1] = rseg(p.value, EPI_STORE, B.ple_val, H);
  rfinish(g);
  rgemv(g, s);
  for (int i = 0; i < P.n; ++i) {  // the gate / norm / conv of a sequence reads its own PLE history
    const int r0 = P.row0[i];
    RPleArgs pm{};
    pm.T = P.T[i];
    pm.X = X + (size_t)r0 * H4;
    pm.key = B.ple_key + (size_t)r0 * H4;
    pm.value = B.ple_val + (size_t)r0 * H;
    pm.norm_key = p.norm_key.as<float>();
    pm.norm_query = p.norm_query.as<float>();
    pm.norm_conv = p.norm_conv.as<float>();
    pm.conv_w = p.conv_w.as<bf16>();
    pm.hist = slots_[P.slot[i]].ple_hist.as<bf16>();
    pm.gv = B.gv + (size_t)r0 * H4;
    pm.gvn = B.gvn + (size_t)r0 * H4;
    pm.eps = c_.eps;
    rple_gate(pm, s);
    rple_conv(pm, s);
  }
}

void Engine::spec_launch_layer_rows_b(int L, const bf16* Xin, bf16* Xout, const FastCtl* ctl, bool mtp) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  RowBufs& B = mtp ? S.mb : S.rb;
  const LayerW& lw = mtp ? w_.mtp.layer : w_.layers[L];
  cudaStream_t s = f.s;
  const BPlan& P = bplan_;
  const int T = P.rows;
  auto base = [&]() {
    RGemvParams p{};
    p.T = T;
    p.active = nullptr;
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

  if (!mtp && !lw.is_attn) {
    const GdnW& g = lw.gdn;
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
    {  // Q9b: conv and recurrence of every sequence in one launch each
      RConvBatch cb;
      RGdnBatch gb;
      cb.n = gb.n = P.n;
      for (int i = 0; i < P.n; ++i) {
        Slot& sl = slots_[P.slot[i]];
        GdnState& st = sl.gdn.at(L);
        const size_t r0 = P.row0[i];
        cb.a[i] = RConvArgs{P.T[i], qkv + r0 * 8192, st.hist.as<bf16>(), g.conv_w.as<bf16>(), cv + r0 * 8192};
        RGdnArgs ga{};
        ga.T = P.T[i];
        ga.conv_out = cv + r0 * 8192;
        ga.ba = ba + r0 * 64;
        ga.A_log = g.A_log.as<float>();
        ga.dt_bias = g.dt_bias.as<float>();
        ga.Sa = st.S.as<float>();
        ga.Sb = sl.x->S2.at(L).as<float>();
        ga.par = &S.devB[P.slot[i]].par;
        ga.nrow = nullptr;
        ga.core = B.core + r0 * 4096;
        gb.a[i] = ga;
      }
      rgdn_conv_b(cb, s);
      rgdn_rec_b(gb, s);
    }
    const bool tc1 = tc_rows_on();  // TC1: the TC kernel takes the raw core rows and runs the gated norm + MXFP8 codes itself
    if (!tc1) rgnorm_rows(B.core, B.z, 4096, g.norm_w.as<bf16>(), c_.eps, B.oq, P.rows, s);  // the gated norm + qdq once per row, not once per CTA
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
  } else {
    const QsaW& q = lw.qsa;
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
    // per-row argument blocks (the T = 1 kernels' arguments, on the state of the sequence the row belongs to)
    auto row_args = [&](int t, int32_t* sel, float* part, AttnPrepArgs& ap, SelArgs& sa, AttnArgs& aa) {
      Slot& sl = slots_[P.slot[P.row_group[t]]];
      AttnCache& c = sl.kv.at(mtp ? c_.n_layers : L);
      bf16* ck = mtp ? sl.x->mck.as<bf16>() : sl.x->ck.at(L).as<bf16>();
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
      sa = SelArgs{ctl + t, ap.iqq, ck, sel, cfg_.max_seq, f.sel_ws.as<float>()};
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
    if (qb_cur_ && T <= ATTN_LANES && P.n <= 4) {
      // QB (DGXI_QSA_ONEPASS_B=1 with DGXI_QSA_ONEPASS=1): one-pass select for the batched cycle. The prep rounds as in the lanes path below; then ONE score launch per row count over the
      // compressed keys of every sequence (each sequence's keys are read once for all its rows), ONE exact long select over all rows (row r at its own ctl[r].pos),
      // the lane attention. Per row bitwise the per-row path (docs/qwen4_results.md QS.2 / QB); works in both graph variants (no long-select dependence).
      for (int i = 0; i < P.n; ++i)  // the rows of the sequences are consecutive from row 0 (the 8-row score workspace is indexed by cycle row)
        if (P.row0[i] != (i ? P.row0[i - 1] + P.T[i - 1] : 0) || P.row0[i] + P.T[i] > ATTN_LANES) throw std::runtime_error("QB: batched rows must be consecutive from row 0 and at most ATTN_LANES (16)");
      int maxT = 0;
      for (int i = 0; i < P.n; ++i) maxT = std::max(maxT, P.T[i]);
      AttnLanes al{};
      SelArgs unused{};
      int nr = 0;
      for (int r = 0; r < maxT; ++r) {
        AttnPrepLanes pl{};
        int n = 0;
        for (int i = 0; i < P.n; ++i) {
          if (P.T[i] <= r) continue;
          const int t = P.row0[i] + r;
          row_args(t, B.selL + (size_t)t * 2052, B.partL + (size_t)nr * ATTN_PART_ROW, pl.a[n], unused, al.a[nr]);
          ++n;
          ++nr;
        }
        pl.n = n;
        attn_prep_lanes(pl, s);
      }
      al.n = nr;
      QsOnePassLanes ql{};
      for (int i = 0; i < P.n; ++i) {
        Slot& sl = slots_[P.slot[i]];
        const bf16* ck = mtp ? sl.x->mck.as<bf16>() : sl.x->ck.at(L).as<bf16>();
        const int ld = qsa_onepass_ld(cfg_.max_seq);
        ql.a[ql.n++] = QsOnePass{ctl + P.row0[i], B.iqq + (size_t)P.row0[i] * IDX_H * IDX_D, ck, B.selL + (size_t)P.row0[i] * 2052,
                                 B.opws + (size_t)P.row0[i] * ld, ld, P.T[i], cfg_.max_seq};
      }
      qsa_select_onepass_b(ql, s);
      attn_decode_lanes(al, s);
    } else if (attn_lanes_ && !sel_needs_long() && T <= ATTN_LANES) {
      // Speed hunt (attention lanes): round r stores the keys of row r of every sequence in one prep launch (rows of different sequences are independent; a
      // sequence's rows stay in stream order across the rounds). Select / split / combine of a row read only cache rows and compressed blocks at or below its own
      // position, which the later rounds do not write, so they run once for all rows after the last prep round. Per row bitwise the per-row launches below.
      // Only in the short-select variant (the lane select has no long-select kernels).
      int maxT = 0;
      for (int i = 0; i < P.n; ++i) maxT = std::max(maxT, P.T[i]);
      SelLanes slv{};
      AttnLanes al{};
      int nr = 0;
      for (int r = 0; r < maxT; ++r) {
        AttnPrepLanes pl{};
        int n = 0;
        for (int i = 0; i < P.n; ++i) {
          if (P.T[i] <= r) continue;
          row_args(P.row0[i] + r, B.selL + (size_t)nr * 2052, B.partL + (size_t)nr * ATTN_PART_ROW, pl.a[n], slv.a[nr], al.a[nr]);
          ++n;
          ++nr;
        }
        pl.n = n;
        attn_prep_lanes(pl, s);
      }
      slv.n = al.n = nr;
      qsa_select_lanes(slv, s);
      attn_decode_lanes(al, s);
    } else {
      for (int t = 0; t < T; ++t) {  // the T = 1 attention kernels, row by row in stream order
        AttnPrepArgs ap;
        SelArgs sa;
        AttnArgs aa;
        row_args(t, B.sel, B.attn_part, ap, sa, aa);
        attn_prep(ap, s);
        qsa_select(sa, s);
        attn_decode(aa, s);
      }
    }
    RGemvParams o = base();
    o.K = 4096;
    o.x = B.ao;
    o.xstride = 4096;
    if (!mtp && !tc_rows_on()) {  // TC1: the TC path makes the MXFP8 codes of the raw rows itself. MXFP8 o_proj: the activation qdq once per row (the drafter's o_proj is BF16 and takes the raw rows)
      rquant_rows(B.ao, 4096, B.oq, P.rows, 4096, s);
      o.xq = B.oq;
    }
    o.nseg = 1;
    o.seg[0] = rseg(d8 ? dq_.o : q.o, EPI_COMBINE, B.attn_out, H);
    rfinish(o);
    o.Xres = Xin;
    o.inj = B.inj_a;
    o.Xout = B.Xm;
    rgemv(o, s);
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
  if (T > 8 && !tc_rows_on()) throw std::runtime_error("spec_launch_layer_rows_b: more than 8 rows need DGXI_TC_ROWS=1");
  if (mtp && T > 8) {
    // TC2: the drafter's CUDA-core MoE takes at most 8 rows: chunks of 8 rows, each with its own top-k, union and kernels (every row's arithmetic is its own)
    for (int t0 = 0; t0 < T; t0 += 8) {
      RMoeArgs c = ma;
      c.T = std::min(8, T - t0);
      c.bi += (size_t)t0 * H;
      c.rlog += (size_t)t0 * 264;
      c.ids += (size_t)t0 * 8;
      c.wts += (size_t)t0 * 8;
      c.hq += (size_t)t0 * (TOPK + 1) * INTER / 2;  // bf16 [T][9][512] inside the f32-sized buffer
      c.Xm += (size_t)t0 * H4;
      c.inj += (size_t)t0 * 8;
      c.Xout += (size_t)t0 * H4;
      rmoe_topk(c, s);
      rmoe_gate_up(c, s);
      rmoe_down_combine(c, s);
    }
    return;
  }
  rmoe_topk(ma, s);
  rmoe_gate_up(ma, s);
  rmoe_down_combine(ma, s);
}

// Drafter rows (all sequences' catch-up rows): hid [N][4H] pre-mixer states, controls S.mctl, post-layer states to Xout, sample hidden in mb.bi.
void Engine::spec_launch_mtp_rows_b(const bf16* hid, bf16* Xout) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  RowBufs& B = S.mb;
  const MtpW& mw = w_.mtp;
  cudaStream_t s = f.s;
  const int T = bplan_.rows;
  const FastCtl* mc = g_mctl_over ? g_mctl_over : S.mctl;  // BR: the batched chain step runs these rows with its own controls
  MtpPreArgs pa{T, w_.embed.as<bf16>(), mc, hid, mw.pre_norm_e.as<float>(), mw.pre_norm_h.as<float>(), c_.eps, B.e1, B.h1};
  mtp_pre_norm(pa, s);
  RGemvParams e{};
  e.T = T;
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
    h.K = 2048;
    h.x = B.h1 + st * H;
    h.xstride = H4;
    h.nseg = 1;
    h.seg[0] = rseg(dq_.dense8 ? dq_.fc_h : mw.fc_hidden, EPI_STORE, B.hh + st * H, H4);
    rfinish(h);
    rgemv(h, s);
  }
  mtp_merge_rows(B.hh, B.ee, T, B.X0, s);
  spec_launch_layer_rows_b(c_.n_layers, B.X0, Xout, mc, true);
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

void Engine::spec_launch_verify_b(int) {
  FastCtx& f = *fast_;
  SpecCtx& S = *spec_;
  RowBufs& B = S.rb;
  cudaStream_t s = f.s;
  const BPlan& P = bplan_;
  const int N = P.rows;
  for (int i = 0; i < P.n; ++i) spec_prep(S.devB + P.slot[i], S.ctl + P.row0[i], S.vtok + P.row0[i], P.T[i], s);
  embed_rows(w_.embed.as<bf16>(), S.ctl, S.XA, N, s);
  bf16* cur = S.XA;
  bf16* nxt = S.XB;
  for (int L = 0; L < c_.n_layers; ++L) {
    if (L == c_.ple_layer) spec_launch_ple_rows_b(cur);
    bf16* out = L == c_.n_layers - 1 ? S.XF : nxt;
    spec_launch_layer_rows_b(L, cur, out, S.ctl, false);
    if (out == nxt) std::swap(cur, nxt);
    else cur = out;
  }
  RHcArgs hf{};
  hf.T = N;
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
  RGemvParams g{};
  g.T = N;
  g.K = 2048;
  g.x = B.bi;
  g.xstride = H;
  g.nseg = 1;
  g.seg[0] = rseg(w_.lm_head, EPI_ARGMAX, S.logits, VOCAB);
  rfinish(g);
  g.am_val = S.am_val;
  g.am_idx = S.am_idx;
  g.am_stride = AMS;
  const int nblk = scr_cur_ ? scr_verify_b(g, s) : rgemv(g, s);  // SH2: screened lm_head (every slot of the plan is eligible; key bit 15)
  argmax_rows(S.am_val, S.am_idx, nblk, AMS, N, S.am_tok, s);
  for (int i = 0; i < P.n; ++i) {
    const int sl = P.slot[i], r0 = P.row0[i], T = P.T[i];
    if (P.samp[i]) {  // exact rejection sampling of this sequence's rows (its own sampler parameters, counts and prompt bitmap)
      SampArgs sa{};
      sa.logits = S.logits + (size_t)r0 * VOCAB;
      sa.V = VOCAB;
      sa.sp = S.sampB + sl;
      sa.counts = S.countsB + (size_t)sl * VOCAB;
      sa.pbits = S.pbitsB + (size_t)sl * (VOCAB / 32 + 2);
      sa.vtok = S.vtok + r0;
      sa.T = T;
      sa.dev_ctr = S.devB + sl;
      sa.pos_fixed = -1;
      sa.scr = S.scr;
      sa.pacc = S.sout;
      sa.res = reinterpret_cast<int32_t*>(S.sout) + 8;
      sa.full = reinterpret_cast<int32_t*>(S.sout) + 16;
      if (P.m1[i]) {  // M1: this sequence's draft was drawn from q (its slot's block)
        sa.q = S.qtokB + (size_t)sl * 8 * VOCAB;
        sa.qstride = VOCAB;
      }
      sample_rows(sa, s);
      spec_accept_samp(S.devB + sl, S.vtok + r0, S.am_tok + r0, T, sa.sp, S.countsB + (size_t)sl * VOCAB, sa.pacc, sa.res, sa.full, s);
    } else {
      spec_accept(S.devB + sl, S.vtok + r0, S.am_tok + r0, T, s);
    }
  }
  // replay of each sequence's GDN states after a partial accept (no-op when every row was committed), then its commit. Q9b: one replay launch per layer for
  // all sequences; a sequence's commit still follows all its replays.
  for (int L = 0; L < c_.n_layers; ++L) {
    if (w_.layers[L].is_attn) continue;
    const int gi = S.gi[L];
    const GdnW& gw = w_.layers[L].gdn;
    RGdnBatch gb;
    gb.n = P.n;
    for (int i = 0; i < P.n; ++i) {
      const int sli = P.slot[i];
      const size_t r0 = P.row0[i];
      Slot& sl = slots_[sli];
      RGdnArgs ga{};
      ga.T = P.T[i];
      ga.conv_out = S.g_conv + (size_t)gi * TMAX * 8192 + r0 * 8192;
      ga.ba = S.g_ba + (size_t)gi * TMAX * 64 + r0 * 64;
      ga.A_log = gw.A_log.as<float>();
      ga.dt_bias = gw.dt_bias.as<float>();
      ga.Sa = sl.gdn.at(L).S.as<float>();
      ga.Sb = sl.x->S2.at(L).as<float>();
      ga.par = &S.devB[sli].par;
      ga.nrow = &S.devB[sli].c;
      ga.core = B.core + r0 * 4096;
      gb.a[i] = ga;
    }
    rgdn_rec_b(gb, s);
  }
  for (int i = 0; i < P.n; ++i) {
    const int sli = P.slot[i], r0 = P.row0[i], T = P.T[i];
    Slot& sl = slots_[sli];
    RCommitArgs ca{};
    ca.T = T;
    ca.s = S.devB + sli;
    ca.a = S.am_tok + r0;
    ca.vtok = S.vtok + r0;
    ca.n_gdn = NGDN;
    for (int L = 0; L < c_.n_layers; ++L) {
      if (w_.layers[L].is_attn) continue;
      const int gi = S.gi[L];
      ca.conv_hist[gi] = sl.gdn.at(L).hist.as<bf16>();
      ca.conv_rows[gi] = S.g_qkv + (size_t)gi * TMAX * 8192 + (size_t)r0 * 8192;
    }
    ca.ple_hist = sl.ple_hist.as<bf16>();
    ca.ple_normed = B.gvn + (size_t)r0 * H4;
    spec_commit(ca, s);
  }
  // drafter catch-up over every row, then each sequence's draft after its last committed row
  for (int i = 0; i < P.n; ++i) mtp_catch_ctl(S.devB + P.slot[i], S.mctl + P.row0[i], S.am_tok + P.row0[i], P.T[i], s);
  spec_launch_mtp_rows_b(S.XF, S.mrows);
  for (int i = 0; i < P.n; ++i) {
    select_row(S.devB + P.slot[i], S.mb.bi + (size_t)P.row0[i] * H, H, S.hrowB + (size_t)i * H, s);
    select_row(S.devB + P.slot[i], S.mrows + (size_t)P.row0[i] * H4, H4, S.mx2B + (size_t)P.slot[i] * H4, s);
  }
  RGemvParams lh{};
  lh.T = P.n;
  lh.K = 2048;
  lh.x = S.hrowB;
  lh.xstride = H;
  lh.nseg = 1;
  lh.seg[0] = rseg(w_.lm_head, EPI_STORE, S.mlogitsB, VOCAB);
  lh.seg[0].rows = P.nd;  // draft vocabulary: the first rows of the lm_head, or of its ordered copy
  if (dv_on(P.nd)) dq_head_seg(lh.seg[0], P.nd, false);
  rfinish(lh);
  rgemv(lh, s);
  for (int i = 0; i < P.n; ++i) {
    if (P.m1[i]) {  // M1: the draft is drawn from q at the request's sampling parameters
      const int sl = P.slot[i];
      DraftSampArgs da{};
      da.s = S.devB + sl;
      da.logits = S.mlogitsB + (size_t)i * VOCAB;
      da.mode = 0;
      da.nv = P.nd;
      da.map = dv_map(P.nd);
      da.sp = S.sampB + sl;
      da.counts = S.countsB + (size_t)sl * VOCAB;
      da.pbits = S.pbitsB + (size_t)sl * (VOCAB / 32 + 2);
      da.scr = S.scr;
      da.q = S.qtokB + (size_t)sl * 8 * VOCAB;
      da.qstride = VOCAB;
      draft_sample(da, s);
    } else {
      draft_pick(S.devB + P.slot[i], S.mlogitsB + (size_t)i * VOCAB, 0, P.nd, dv_map(P.nd), s);
    }
    mtp_chain_arm(S.devB + P.slot[i], s);
  }
  // BR: batched MTP chain steps (K >= 2 sequences): step st runs one drafter row per sequence that still needs a draft (sorted by chain steps, so the rows of a step are a prefix
  // of the previous step's rows and the hidden rows are carried in place), the solo chain graph's arithmetic per row: mtp_chain_ctl per sequence, the drafter layer rows with
  // the sequence's own MTP KV, one drafter lm_head over the rows, draft_pick mode 1 per sequence.
  int ord[4], nch = 0;
  for (int i = 0; i < P.n; ++i)
    if (g_br_chk[i] > 0) ord[nch++] = i;
  if (nch > 0) {
    std::stable_sort(ord, ord + nch, [&](int a, int b) { return g_br_chk[a] > g_br_chk[b]; });
    const BPlan save = bplan_;
    const int nd = save.nd, maxst = g_br_chk[ord[0]];
    int slv[4];
    for (int j = 0; j < nch; ++j) {
      slv[j] = save.slot[ord[j]];
      CUDA_CHECK(cudaMemcpyAsync(g_br.chx + (size_t)j * H4, S.mx2B + (size_t)slv[j] * H4, (size_t)H4 * 2, cudaMemcpyDeviceToDevice, s));
    }
    for (int st = 0; st < maxst; ++st) {
      int m = 0;
      while (m < nch && g_br_chk[ord[m]] > st) ++m;
      BPlan C;
      C.n = m;
      C.rows = m;
      C.nd = nd;
      for (int j = 0; j < m; ++j) {
        C.slot[j] = slv[j];
        C.row0[j] = j;
        C.T[j] = 1;
        C.row_group[j] = j;
        mtp_chain_ctl(S.devB + slv[j], g_br.mctl1 + j, s);
      }
      // Invariant: no `active` gating is needed for these rows: ext sequences have conf_tau = 0 and n_prod <= 4 < 8.
      // RAII: the plan and the controls override are restored even if the launch throws.
      struct BrChainGuard {
        BPlan& bp;
        BPlan sv;
        ~BrChainGuard() {
          bp = sv;
          g_mctl_over = nullptr;
        }
      } gd{bplan_, save};
      bplan_ = C;
      g_mctl_over = g_br.mctl1;
      spec_launch_mtp_rows_b(g_br.chx, g_br.chx);
      RGemvParams ch{};
      ch.T = m;
      ch.K = 2048;
      ch.x = S.mb.bi;
      ch.xstride = H;
      ch.nseg = 1;
      ch.seg[0] = rseg(w_.lm_head, EPI_STORE, S.mlogitsB, VOCAB);
      ch.seg[0].rows = nd;
      if (dv_on(nd)) dq_head_seg(ch.seg[0], nd, false);
      rfinish(ch);
      rgemv(ch, s);
      for (int j = 0; j < m; ++j) draft_pick(S.devB + slv[j], S.mlogitsB + (size_t)j * VOCAB, 1, nd, dv_map(nd), s);
    }
  }
}

// PLE offload (shadow / disk): the table rows of the verify rows (2, BR: T) of every sequence of the plan (pending token + its draft, from the host copy of the
// sequence's SpecDev), staged like ple_stage_verify does for one sequence. Row r of the plan = entries [16 r, 16 r + 16) of the verify buffer.
void Engine::ple_stage_batch() {
  const auto t0 = clk::now();
  PleW& p = w_.ple;
  const BPlan& P = bplan_;
  int64_t ids[PleStage::kRowsPerSeq * 16];
  for (int i = 0; i < P.n; ++i) {
    const SpecDev& l = slots_[P.slot[i]].x->last;
    int32_t vt[8];  // BR: T rows per sequence: the pending token and its drafts (the PLD proposal of this cycle replaces the device's MTP drafts)
    vt[0] = l.tok;
    for (int t = 1; t < P.T[i]; ++t) vt[t] = g_br_pm[i] > 0 ? g_br_pd[i][t - 1] : l.draft[t - 1];
    int64_t ctx[2] = {l.ple_ctx[0], l.ple_ctx[1]};
    dgxi::ngram_q4m::hash_ids(vt, P.T[i], ctx, c_.eos, p.mult.data(), p.sizes.data(), p.offsets.data(), ids + (size_t)P.row0[i] * 16);
  }
  const int64_t n = (int64_t)P.rows * 16;
  ple_->gather(ple_->vr, ids, n);
  if (p.staged) {
    ple_->inject_tag(ple_->vr, 0, n);
    std::atomic_thread_fence(std::memory_order_release);
    ple_->ready_set(1);
  } else {
    ple_->upload(ple_->vr, n, 0, fast_->s);
  }
  ple_->c_verify.fetch_add(1, std::memory_order_relaxed);
  const uint64_t dt = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count();
  ple_->note_stage(dt, (uint64_t)n);
  ple_->note_stage_kind(1, dt);
}

// One batched cycle of `slots` (decoding slots, K = 1, 2 rows each). Row layout is by ascending slot index so that a (slot mask, sampled mask) always maps to the
// same graph. The bound slot is parked; no slot is bound afterwards.
void Engine::spec_cycle_batch(const std::vector<int>& slots, std::vector<std::vector<int32_t>>& out) {
  if (!spec_) throw std::runtime_error("spec_cycle_batch: no speculation state");
  const int n = (int)slots.size();
  if (n < 1 || n > kMaxSlots || n * 2 > TMAX) throw std::runtime_error("spec_cycle_batch: 1 to 4 slots");
  if (slots_.empty()) throw std::runtime_error("spec_cycle_batch: slots_init was not called");
  slot_park();
  // review 4 (H4): every check that can fail runs before a slot gives up DFlash (a BatchSlotError used to strip it from the healthy slots of the plan as well)
  {
    int mask0 = 0, nd0 = 0;
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return slots[a] < slots[b]; });
    for (int k = 0; k < n; ++k) {
      const int sl = slots[ord[k]];
      if (sl < 0 || sl >= n_slots_ || (mask0 >> sl & 1)) throw std::runtime_error("spec_cycle_batch: bad or repeated slot");
      SlotX& x = *slots_[sl].x;
      if (inj_batch_slot_.load() == sl) {
        inj_batch_slot_.store(-1);
        throw BatchSlotError(sl, "injected batch plan failure (test seam)");
      }
      if (x.fatal) throw BatchSlotError(sl, "spec_cycle_batch: a staged-row check failed in an earlier cycle of slot " + std::to_string(sl));
      if (!x.active || x.done) throw BatchSlotError(sl, "spec_cycle_batch: slot " + std::to_string(sl) + " is not decoding");
      if (x.last.pos + 10 > slots_[sl].cap) throw BatchSlotError(sl, "spec_cycle_batch: no room left in the sequence");
      if (k == 0) nd0 = x.nd;
      else if (x.nd != nd0) throw BatchSlotError(sl, "spec_cycle_batch: slots with different draft vocabularies");
      mask0 |= 1 << sl;
    }
  }
  // S2: a batched cycle is MTP (K = 1) and leaves the DFlash drafter state behind: the sequences of these slots give up DFlash for the rest of their request
  for (int sl : slots)
    if (sl >= 0 && sl < n_slots_) {
      // S3: a sampled DFlash sequence drew its pending draft from q (the walk's); from here on its drafts come from MTP, and they must keep being drawn from q and
      // verified against it (point-mass verification of a q-drawn draft is not exact), so the sequence switches M1 on for the rest of its request
      if (slots_[sl].x->df && slots_[sl].x->sampling && slots_[sl].x->o.sp.temperature > 0.f) {
        slots_[sl].x->o.q_draft = true;
        // review 4 (H3): the q rows of the drafts that do not exist yet must be 0 outside the draft vocabulary (draft_sample_kernel clears only its own window); the pending drafts' rows stay
        const int np = std::max(1, std::min(8, (int)slots_[sl].x->last.n_prod));
        CUDA_CHECK(cudaMemsetAsync(spec_->qtokB + (size_t)sl * 8 * VOCAB + (size_t)np * VOCAB, 0, (size_t)(8 - np) * VOCAB * 4, fast_->s));
      }
      slots_[sl].x->df = false;
      if (df_owner_slot_ == sl) df_owner_slot_ = -1;
    }
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  const auto t0 = clk::now();
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return slots[a] < slots[b]; });
  BPlan P;
  P.n = n;
  int mask = 0, smask = 0, m1mask = 0;
  bool scr_all = scr_ready_;  // SH2: the screened lm_head runs only if every slot of the plan is eligible
  for (int k = 0; k < n; ++k) {
    const int sl = slots[order[k]];
    SlotX& x = *slots_[sl].x;
    // review 3 (M5) / review 4 (H4): the checks of this slot ran above, before any state changed
    if (k == 0) P.nd = x.nd;
    P.slot[k] = sl;
    P.samp[k] = x.sampling;
    P.m1[k] = spec_m1_on(x);
    mask |= 1 << sl;
    if (x.sampling) smask |= 1 << sl;
    if (P.m1[k]) m1mask |= 1 << sl;
    scr_all = scr_all && scr_ok(x.o, x.sampling);  // SH2
  }
  // BR: rows per sequence (default 2 each = K = 1; DGXI_BATCH_ROWS=1: the allocator below), PLD drafts, chain steps
  int Tk[4] = {2, 2, 2, 2}, chk[4] = {0, 0, 0, 0}, pmv[4] = {0, 0, 0, 0}, pmu[4] = {0, 0, 0, 0}, nprod[4] = {1, 1, 1, 1};
  for (int k = 0; k < 4; ++k) g_br_pm[k] = 0;
  const int brm = br_mode();  // BR: once per cycle
  if (brm && n >= 2) {
    const BrCfg& bc = brc();
    const PldCfg& pc = pld_cfg();
    BrIn in[4];
    int capA[4], capB[4], TA[4], TB[4];
    for (int k = 0; k < n; ++k) {
      SlotX& x = *slots_[P.slot[k]].x;
      BrIn& b = in[k];
      b.ext = !P.m1[k] && !(x.o.tau > 0) && (brm != 3 || n <= 2);  // mode 3 = restricted: MTP chain rows only at n = 2 (PLD rows at any n when rows are spare)
      b.n_prod = nprod[k] = x.pld_noq ? 1 : std::max(1, x.last.n_prod);  // review 4 (H4): after a PLD cycle without the query pass the block in draft[] is stale
      x.pld_noq = false;
      constexpr double prior[3] = {0.80, 0.68, 0.55};
      constexpr double kW = 6.0;
      for (int j = 0; j < 3; ++j) b.al[j] = (x.last.acc_pos[j] - x.pst.off_acc[j] + kW * prior[j]) / (x.last.try_pos[j] - x.pst.off_try[j] + kW);
      b.pp = (x.pst.bp_s + kW * 0.82) / (x.pst.bp_t + kW);
      if (bc.pld && pc.mtp && x.pld && !P.m1[k]) {  // PLD2's lookup (history only): the proposal's drafts are verified like MTP rows
        PldCfg pcm = pc;
        pcm.minlen = pc.mtp_minlen;
        int Lh = 0;
        int m = x.pld->plan(pcm, g_br_pd[k], &Lh);
        if (m > 0 && Lh < 12) m = std::min(m, pc.mtp_lowm);
        m = std::min(m, std::min(bc.pmax, std::max(0, x.last.max_new - x.last.gen - 1)));
        b.pm = pmv[k] = m;
      }
      capA[k] = b.pm > 0 ? 1 + b.pm : (b.ext ? 1 + bc.kmax : 2);   // desired rows: what the chain should produce for the next cycle
      if (x.o.k > 0) capA[k] = std::min(capA[k], b.pm > 0 ? capA[k] : 1 + x.o.k);  // a request's fixed K bounds its MTP rows (PLD rows ignore K, as solo PLD2)
      capB[k] = std::min(capA[k], b.pm > 0 ? capA[k] : 1 + b.n_prod);  // rows this cycle: the drafts that exist
    }
    br_alloc(n, in, capA, TA, brm);
    br_alloc(n, in, capB, TB, brm);
    for (int k = 0; k < n; ++k) {
      Tk[k] = TB[k];
      chk[k] = pmv[k] > 0 ? 0 : std::max(0, TA[k] - 2);  // chain steps after the first draft: the next cycle may have TA - 1 drafts
      g_br_pm[k] = pmv[k];
    }
  }
  int rows = 0;
  for (int k = 0; k < n; ++k) {
    P.T[k] = Tk[k];
    pmu[k] = pmv[k] > 0 ? std::min(pmv[k], P.T[k] - 1) : 0;  // PLD drafts actually verified (the allocator may give fewer rows than proposed)
    P.row0[k] = rows;
    for (int t = 0; t < Tk[k]; ++t) P.row_group[rows + t] = k;
    rows += Tk[k];
    g_br_chk[k] = chk[k];
  }
  for (int k = n; k < 4; ++k) g_br_chk[k] = 0;
  P.rows = rows;
  bplan_ = P;
  g_br.rowhist[std::min(rows, 16)] += 1;
  const uint32_t pat = br_pat(n, Tk, chk);
  if (pat) {
    g_br.cyc += 1;
    for (int k = 0; k < n; ++k) {
      g_br.seqcyc += 1;
      g_br.hist[Tk[k]] += 1;
      g_br.pld_seq += pmu[k] > 0;
      g_br.pld_drafts += pmu[k];
      g_br.chain_cyc += chk[k] > 0;
    }
  }
  br_bufs();  // BR: buffers of the batched chain step / PLD drafts, before any capture
  for (int k = 0; k < n; ++k)
    if (pmv[k] > 0) {  // PLD rows: the proposal replaces the device's MTP drafts (one stream-ordered pinned H2D copy per sequence, before the graph)
      std::memcpy(g_br.pd + 8 * k, g_br_pd[k], (size_t)pmv[k] * 4);
      CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(S.devB + P.slot[k]) + offsetof(SpecDev, draft), g_br.pd + 8 * k, (size_t)pmv[k] * 4, cudaMemcpyHostToDevice, f.s));
    }
  // Q9b: every sequence below 64K rows: the graph without the long-select kernels (no-ops for such rows)
  bool shortp = sel_short_ && cfg_.max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB;
  for (int k = 0; k < n; ++k) shortp = shortp && slots_[P.slot[k]].x->last.pos + 24 < 65536;
  qb_cur_ = qsa_onepass_b_on();  // QB: once per cycle, for the key and the launches of the (lazy) capture
  const int key = mask | (smask << 4) | (shortp ? 256 : 0) | (m1mask << 10) | (scr_all ? 1 << 15 : 0) | (qb_cur_ ? 1 << 16 : 0) | (br_pat_id(pat) << 17);  // SH2: bit 15 = screened lm_head; QB: bit 16 = one-pass select; BR: bits 17+ = (T, chain steps) pattern id
  ScrScope scr_scope_(scr_cur_, scr_all);  // SH2: the (lazy) capture below launches the screened variant; spec_launch_verify_b reads scr_cur_
  SelLongGuard sel_guard(!shortp);
  if (bg_pdl_ != f.pdl || bg_fp8_ != kv_fp8_ || bg_nd_ != P.nd) {
    for (auto& kv : bgraphs_) cudaGraphExecDestroy(kv.second);
    bgraphs_.clear();
    bg_pdl_ = f.pdl;
    bg_fp8_ = kv_fp8_;
    bg_nd_ = P.nd;
  }
  bool graph = true;
  for (int k = 0; k < n; ++k) graph = graph && slots_[P.slot[k]].x->o.graph;
  if (ple_) ple_vr_arm();  // PLE offload (disk): late staging, the graph is launched first and the rows follow
  try {
  if (!graph) {
    spec_launch_verify_b(key);
  } else {
    auto it = bgraphs_.find(key);
    if (it == bgraphs_.end()) {
      const auto tcap = clk::now();
      cudaGraph_t g;
      CUDA_CHECK(cudaStreamBeginCapture(f.s, cudaStreamCaptureModeThreadLocal));
      try {
        spec_launch_verify_b(key);
      } catch (...) {
        cudaStreamEndCapture(f.s, &g);
        throw;
      }
      CUDA_CHECK(cudaStreamEndCapture(f.s, &g));
      cudaGraphExec_t e;
      { const cudaError_t ie_ = cudaGraphInstantiate(&e, g, 0); if (ie_ != cudaSuccess) { cudaGraphDestroy(g); CUDA_CHECK(ie_); } }  // review 3 (q10 H12): no leaked cudaGraph_t
      cudaGraphDestroy(g);
      it = bgraphs_.emplace(key, e).first;
      bstats_.captured += 1;
      if (pat) {  // BR: a lazy capture of a (T, chain) pattern that was not warmed
        g_br.lazy_cap += 1;
        g_br.lazy_ms += ms_since(tcap);
      }
    }
    CUDA_CHECK(cudaGraphLaunch(it->second, f.s));
  }
  } catch (...) {
    for (int k = 0; k < 4; ++k) g_br_chk[k] = g_br_pm[k] = 0;
    g_mctl_over = nullptr;
    ple_release_late();  // review 3 (q10 M2): an eager launch that threw after layer 1 left a kernel spinning on the late-staging flag
    throw;
  }
  if (ple_) {
    try {
      ple_stage_batch();
    } catch (...) {
      if (w_.ple.staged) {  // the graph is launched and may wait on the flag: release it, let it finish, then fail
        ple_->ready_set(2);
        cudaStreamSynchronize(f.s);
        try {
          ple_->clear_decode_err(f.s);  // review 2 (C4)
        } catch (...) {
        }
      }
      for (int k = 0; k < P.n; ++k) slots_[P.slot[k]].x->fatal = true;  // review 4 (H13): the graph has already changed the state of every slot of the plan
      throw;
    }
    ple_verify_post_launch(P.rows);
  }
  CUDA_CHECK(cudaMemcpyAsync(S.hostB, S.devB, sizeof(SpecDev) * kMaxSlots, cudaMemcpyDeviceToHost, f.s));
  if (ple_) ple_->enqueue_readback(f.s);  // the staged-row check flag rides along
  CUDA_CHECK(cudaStreamSynchronize(f.s));
  if (ple_) {
    try {
      ple_consume_check();  // nothing of this cycle is used when a staged-row check failed
    } catch (...) {
      for (int k = 0; k < n; ++k) slots_[P.slot[k]].x->fatal = true;
      throw;
    }
  }
  const double ms = ms_since(t0);
  out.assign(n, {});
  for (int k = 0; k < n; ++k) {
    const int sl = P.slot[k];
    SlotX& x = *slots_[sl].x;
    const SpecDev& d = S.hostB[sl];
    const SpecDev before = x.last;  // BR: auto-K counters before this cycle
    x.last = d;
    std::vector<int32_t>& o = out[order[k]];
    o.assign(d.emit, d.emit + std::max(0, std::min(d.n_emit, 8)));
    x.done = d.done != 0;
    x.n_cycles += 1;
    x.n_tokens += (int64_t)o.size();
    x.n_rows += P.T[k];
    const int mv = pmu[k];  // == min(pmv[k], P.T[k] - 1) when pmv[k] > 0
    if (x.pld) x.pld->commit(o.data(), (int)o.size(), mv);  // PLD2: the history of the request sees the tokens of every cycle (BR: m_used = the PLD drafts of this row allocation)
    if (mv > 0) {  // BR: auto-K / the allocator must not learn the MTP's acceptance from PLD rows (as PLD2): their counter increments go to the offsets
      for (int i = 0; i < 8; ++i) {
        x.pst.off_acc[i] += d.acc_pos[i] - before.acc_pos[i];
        x.pst.off_try[i] += d.try_pos[i] - before.try_pos[i];
      }
      const int a = std::max(0, (int)o.size() - 1);
      x.pst.bp_s += std::min(a, mv);
      x.pst.bp_t += std::min(a, mv) + (a < mv ? 1 : 0);
      g_br.pld_acc += std::min(a, mv);
    } else if (brm) {
      x.pst.mtp_cyc += 1;
    }
    x.ms_cycles += ms;
    x.K_next = x.o.k > 0 ? x.o.k : 2;  // a solo cycle after a batched one starts from here
    x.T_next = 2;
  }
  bstats_.cycles += 1;
  for (int k = 0; k < 4; ++k) g_br_chk[k] = g_br_pm[k] = 0;
  bstats_.rows += P.rows;
  bstats_.ms += ms;
}

bool Engine::sel_needs_long() const { return qsa_select_long_on() && cfg_.max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB; }

void Engine::set_attn_lanes(bool on) {
  if (on == attn_lanes_) return;
  if (!slots_.empty()) throw std::runtime_error("set_attn_lanes: call it before slots_init (the slots keep captured graphs)");
  if (spec_ && spec_->active) throw std::runtime_error("set_attn_lanes: a speculation is active");
  CUDA_CHECK(cudaDeviceSynchronize());
  if (spec_) {
    for (auto& kv : spec_->graphs) cudaGraphExecDestroy(kv.second);
    spec_->graphs.clear();
  }
  for (auto& kv : bgraphs_) cudaGraphExecDestroy(kv.second);
  bgraphs_.clear();
  attn_lanes_ = on;
}

void Engine::set_qsa_onepass(bool on) {  // QS
  if (on == qsa_onepass_on()) return;
  if (spec_ && spec_->active) throw std::runtime_error("set_qsa_onepass: a speculation is active");
  CUDA_CHECK(cudaDeviceSynchronize());
  qsa_onepass_set(on);  // the verify / chain graphs are keyed by the flag (spec_run_graph), QB: the batched graphs are keyed by it too (bit 16)
}

void Engine::set_qsa_onepass_b(bool on, bool between_cycles) {  // between_cycles: A/B seam of the benches, the flag is read once per cycle (qb_cur_)  // QB
  if (on == qsa_onepass_b_on()) return;
  if (!between_cycles && spec_ && spec_->active) throw std::runtime_error("set_qsa_onepass_b: a speculation is active");
  CUDA_CHECK(cudaDeviceSynchronize());
  qsa_onepass_b_set(on);  // the batched graphs are keyed by it (bit 16), both variants coexist
}

void Engine::batch_warm(int nd) {
  if (!spec_ || slots_.empty()) return;
  slot_park();
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  fast_set_pdl(true);
  f.pdl = true;
  nd = nd <= 0 ? VOCAB : std::min(nd, VOCAB);  // review 3 (q10 M3): 0 = the full vocabulary (it used to clamp to 1 and warm useless graphs)
  if (bg_pdl_ != f.pdl || bg_fp8_ != kv_fp8_ || bg_nd_ != nd) {
    for (auto& kv : bgraphs_) cudaGraphExecDestroy(kv.second);
    bgraphs_.clear();
    bg_pdl_ = f.pdl;
    bg_fp8_ = kv_fp8_;
    bg_nd_ = nd;
  }
  (void)S;
  br_bufs();
  struct ChkReset { ~ChkReset() { for (int i = 0; i < 4; ++i) g_br_chk[i] = 0; } } chk_reset_;  // also when a capture throws
  const auto t0 = clk::now();
  const bool has_long = cfg_.max_seq / 4 + 1 > QSA_ONCHIP_MAX_NB;  // Q9b: the short variant (no long-select kernels) of every graph as well
  for (int variant = 0; variant < (has_long ? 2 : 1); ++variant)
  for (int smp = 0; smp < 2; ++smp) {
    SelLongGuard sel_guard(variant == 0 ? true : false);
    for (int mask = 1; mask < (1 << n_slots_); ++mask) {
      if (__builtin_popcount(mask) < 2) continue;
      BPlan P0;
      P0.nd = nd;
      int k = 0, smask = 0, m1mask = 0;
      for (int sl = 0; sl < n_slots_; ++sl) {
        if (!(mask >> sl & 1)) continue;
        P0.slot[k] = sl;
        P0.samp[k] = smp != 0;
        P0.m1[k] = smp != 0 && q_draft_default();  // M1 variant of the default (a request that opts out captures its graph lazily)
        if (smp) smask |= 1 << sl;
        if (P0.m1[k]) m1mask |= 1 << sl;
        ++k;
      }
      P0.n = k;
      // BR: the (T, chain steps) patterns of the common row mixes (MTP K = 2 for two sequences at 2 / 3 sequences: pattern 0 = every sequence at K = 1 is the default graph); PLD mixes are captured lazily
      std::vector<std::vector<std::pair<int, int>>> pats = {{}};
      if (br_warm_wanted() && m1mask == 0) {
        if (k == 2) pats = {{}, {{3, 1}, {3, 1}}, {{2, 0}, {3, 1}}, {{3, 1}, {2, 0}}};
        if (k == 3) pats = {{}, {{3, 1}, {3, 1}, {2, 0}}, {{3, 1}, {2, 0}, {3, 1}}, {{2, 0}, {3, 1}, {3, 1}}};
      }
      for (const auto& pv : pats) {
      BPlan P = P0;
      int Tw[4] = {2, 2, 2, 2}, cw[4] = {0, 0, 0, 0}, r0 = 0;
      for (size_t i = 0; i < pv.size(); ++i) Tw[i] = pv[i].first, cw[i] = pv[i].second;
      for (int i = 0; i < k; ++i) {
        P.T[i] = Tw[i];
        P.row0[i] = r0;
        for (int t = 0; t < Tw[i]; ++t) P.row_group[r0 + t] = i;
        r0 += Tw[i];
        g_br_chk[i] = cw[i];
      }
      for (int i = k; i < 4; ++i) g_br_chk[i] = 0;
      P.rows = r0;
      bplan_ = P;
      qb_cur_ = qsa_onepass_b_on();
      for (int sv = scr_ready_ ? 1 : 0; sv >= 0; --sv) {  // SH2: the screened variant and the full-head variant (a plan with an ineligible slot) are both warmed
      const int key = mask | (smask << 4) | (variant ? 256 : 0) | (m1mask << 10) | (sv ? 1 << 15 : 0) | (qb_cur_ ? 1 << 16 : 0) | (br_pat_id(br_pat(k, Tw, cw)) << 17);
      ScrScope scr_scope_(scr_cur_, sv != 0);
      if (bgraphs_.count(key)) continue;
      cudaGraph_t g;
      CUDA_CHECK(cudaStreamBeginCapture(f.s, cudaStreamCaptureModeThreadLocal));
      try {
        spec_launch_verify_b(key);
      } catch (...) {
        cudaStreamEndCapture(f.s, &g);
        throw;
      }
      CUDA_CHECK(cudaStreamEndCapture(f.s, &g));
      cudaGraphExec_t e;
      { const cudaError_t ie_ = cudaGraphInstantiate(&e, g, 0); if (ie_ != cudaSuccess) { cudaGraphDestroy(g); CUDA_CHECK(ie_); } }  // review 3 (q10 H12): no leaked cudaGraph_t
      cudaGraphDestroy(g);
      bgraphs_.emplace(key, e);
      bstats_.captured += 1;
      }
      for (int i = 0; i < 4; ++i) g_br_chk[i] = 0;
      }
    }
  }
  bstats_.warm_ms = ms_since(t0);
}

std::map<std::string, double> Engine::batch_stats() {
  std::map<std::string, double> r = screen_stats(false);  // SH2: scr_* counters (empty unless the screening head is ready)
  r["cycles"] = (double)bstats_.cycles;
  r["rows"] = (double)bstats_.rows;
  r["ms"] = bstats_.ms;
  r["graphs"] = (double)bgraphs_.size();
  r["captured"] = (double)bstats_.captured;
  r["warm_ms"] = bstats_.warm_ms;
  r["pf_steps"] = (double)bstats_.pf_steps;
  r["pf_rows"] = (double)bstats_.pf_rows;
  r["pf_step_ms"] = bstats_.pf_step_ms;
  r["pf_end_ms"] = bstats_.pf_end_ms;
  r["pf_finishes"] = (double)bstats_.pf_finishes;
  r["pf_finish_ms"] = bstats_.pf_finish_ms;
  r["br_on"] = (double)br_mode();  // BR counters (cycles with a non-default row pattern, sequence-cycles by rows, PLD sequence-cycles / drafts / accepted, chained sequence-cycles, lazy captures)
  r["br_cyc"] = (double)g_br.cyc;
  r["br_seqcyc"] = (double)g_br.seqcyc;
  r["br_pld_seq"] = (double)g_br.pld_seq;
  r["br_pld_drafts"] = (double)g_br.pld_drafts;
  r["br_pld_acc"] = (double)g_br.pld_acc;
  r["br_chain_seq"] = (double)g_br.chain_cyc;
  for (int t = 2; t <= 8; ++t) r["br_T" + std::to_string(t)] = (double)g_br.hist[t];
  for (int t = 2; t <= 16; ++t) r["br_R" + std::to_string(t)] = (double)g_br.rowhist[t];  // TC2: batched cycles with t rows in total
  r["br_patterns"] = (double)g_br_pat.size();
  r["br_lazy_cap"] = (double)g_br.lazy_cap;
  r["br_lazy_ms"] = g_br.lazy_ms;
  return r;
}

}  // namespace q4m
