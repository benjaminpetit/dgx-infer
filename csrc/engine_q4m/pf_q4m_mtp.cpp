// Q8: fast drafter (MTP) prefill for the q4m engine (docs/qwen4_results.md Q8).
//
// What the drafter's prefill has to produce. Every later drafter step reads only the MTP layer's attention state: K, V, the raw indexer keys (and the
// compressed keys built from them). K, V and the raw key of row j depend on that row's own merged input X_j = merge(fc_hidden(norm(x4_j)), fc_embedding(norm(embed(tok_{j+1}))))
// through the layer's attention hyperconnection (block input) and the k / v / indexer projections; nothing downstream of the K / V / indexer stores (select,
// attention, o_proj, the BF16 MoE, the final mixer) feeds any state the later steps read. The reference path (Engine::mtp_forward) computes those outputs and
// spec_begin discards them for every row but the last prompt row, which is still run through the reference path (one row, needs the first generated token).
// So the fast prefill stops after the K / V / indexer stores. The drafter state is the same state, row for row; only
// the bf16 summation order of the GEMMs differs from the reference (pg_gemm vs the naive Q2 kernel).
//
// Per chunk of the main prefill, straight from the main model's pre-mixer state of the chunk (device resident, no host round trip):
//   gather_embed -> rms (pre_norm_e) -> BF16 GEMM fc_embedding            e   [n][2048]
//   rms (pre_norm_h, 8192 wide) -> BF16 GEMM fc_hidden on [4n][2048]      h   [n][4][2048]
//   merge h + e -> X [n][8192] -> attention HC (norm, down + inject, up + mix) -> block input [n][2048]
//   one BF16 GEMM k | v | indexer (the q projection is not needed) -> k_norm + rope + K store, V store, raw indexer key store
// All kernels are those of the main fast prefill (pg_gemm, rms_gemma, HCMIX epilogue); no host synchronisation inside a chunk but the token upload.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/pf_q4m_mtp.hpp"
#include "engine_q4m/pf_q4m_ops.hpp"

namespace q4m {
namespace {
constexpr int kSub = 2048;  // rows per drafter sub-chunk (scratch size); results do not depend on it (rows are independent)
constexpr int LDKVI = 1664;  // k 512 | v 512 | indexer 640

PgSeg seg_bf16(const Linear& l, bf16* y, int ldy) {
  PgSeg sg;
  sg.w = l.w.as<uint8_t>();
  sg.sc = nullptr;
  sg.rows = l.N;
  sg.wfmt = PGW_BF16;
  sg.y = y;
  sg.ldy = ldy;
  return sg;
}
}  // namespace

struct Engine::MtpPf {
  DeviceBuffer slab;
  int64_t* tok = nullptr;
  bf16 *e0 = nullptr, *e1 = nullptr, *e = nullptr, *h1 = nullptr, *h = nullptr, *Xg = nullptr, *xn = nullptr, *low = nullptr, *inj = nullptr, *bi = nullptr,
        *kvi = nullptr;
  float* part = nullptr;
  // statistics of the latest spec_begin
  struct Ev {
    cudaEvent_t a, b;
  };
  std::vector<Ev> evs;
  double ms_main = 0, ms_mtp_host = 0;
  int rows = 0, chunks = 0;
  std::vector<uint16_t> last_sample;
  bool fast_used = false;

  void assign(uint8_t* base, size_t& total) {
    size_t off = 0;
    auto take = [&](size_t n) {
      uint8_t* r = base ? base + off : nullptr;
      off += (n + 255) / 256 * 256;
      return r;
    };
    const size_t c = kSub;
    tok = (int64_t*)take(c * 8);
    e0 = (bf16*)take(c * 2048 * 2);
    e1 = (bf16*)take(c * 2048 * 2);
    e = (bf16*)take(c * 2048 * 2);
    h1 = (bf16*)take(c * 8192 * 2);
    h = (bf16*)take(c * 8192 * 2);
    Xg = (bf16*)take(c * 8192 * 2);
    xn = (bf16*)take(c * 8192 * 2);
    low = (bf16*)take(c * 256 * 2);
    inj = (bf16*)take(c * 8 * 2);
    bi = (bf16*)take(c * 2048 * 2);
    kvi = (bf16*)take(c * LDKVI * 2);
    part = (float*)take(4 * c * 260 * 4);
    total = off;
  }
  void ensure() {
    if (slab.ptr) return;
    size_t total = 0;
    assign(nullptr, total);
    slab = DeviceBuffer::alloc(total);
    CUDA_CHECK(cudaMemset(slab.ptr, 0, slab.bytes));
    assign(slab.as<uint8_t>(), total);
  }
  void drop_events() {
    for (auto& v : evs) {
      cudaEventDestroy(v.a);
      cudaEventDestroy(v.b);
    }
    evs.clear();
  }
  ~MtpPf() { drop_events(); }
};

// One chunk of the drafter prefill: rows j = 0 .. m - 1 pair the pre-mixer state of row j of the latest main prefill chunk (device resident) with token
// next_ids[j] (the prompt token after it); MTP position pos0 + j.
void Engine::mtp_pf_chunk(const int64_t* next_ids, int m, int pos0) {
  if (m <= 0) return;
  if (!w_.mtp.loaded) throw std::runtime_error("MTP not loaded");
  if (!mpf_) mpf_ = std::make_shared<MtpPf>();
  MtpPf& M = *mpf_;
  M.ensure();
  const PfHandle ph = pf_handle();
  const MtpW& mw = w_.mtp;
  const LayerW& lw = mw.layer;
  const QsaW& q = lw.qsa;
  const HcW& hc = lw.attn_hc;
  if (q.k.fmt != WFmt::BF16 || q.v.fmt != WFmt::BF16 || q.idx.fmt != WFmt::BF16 || mw.fc_embedding.fmt != WFmt::BF16 || mw.fc_hidden.fmt != WFmt::BF16 ||
      hc.down.fmt != WFmt::BF16 || hc.up.fmt != WFmt::BF16 || (hc.inject.N && hc.inject.fmt != WFmt::BF16))
    throw std::runtime_error("mtp_pf_chunk: expects BF16 drafter weights");
  AttnCache& c = kv_.at(c_.n_layers);
  if (c.len != pos0) throw std::runtime_error("mtp_pf_chunk: MTP KV length " + std::to_string(c.len) + " != pos0 " + std::to_string(pos0));
  if (pos0 + m > live_cap()) throw std::runtime_error("mtp_pf_chunk: max_seq exceeded");
  vis_check_rows(pos0 + m);
  MtpPf::Ev ev{};
  cudaEventCreate(&ev.a);
  cudaEventCreate(&ev.b);
  cudaEventRecord(ev.a, 0);
  for (int r0 = 0; r0 < m; r0 += kSub) {
    const int n = std::min(kSub, m - r0);
    const bf16* X4 = ph.X + (size_t)r0 * H4;
    CUDA_CHECK(cudaMemcpy(M.tok, next_ids + r0, (size_t)n * 8, cudaMemcpyHostToDevice));
    // e = fc_embedding(rms(embed(next token)))
    gather_embed(w_.embed.as<bf16>(), M.tok, n, M.e0);
    rms_gemma(M.e0, n, 1, H, H, 0, M.e1, H, 0, nullptr, mw.pre_norm_e.as<float>(), false, c_.eps);
    {
      PgParams p;
      p.M = n;
      p.K = H;
      p.a = M.e1;
      p.lda = H;
      p.seg[0] = seg_bf16(mw.fc_embedding, M.e, H);
      p.nseg = 1;
      p.col0[1] = H;
      pg_gemm(p, 0);
    }
    // h = fc_hidden(rms(x4)) on the [4n][2048] view
    rms_gemma(X4, n, 1, H4, H4, 0, M.h1, H4, 0, nullptr, mw.pre_norm_h.as<float>(), false, c_.eps);
    {
      PgParams p;
      p.M = n * S;
      p.K = H;
      p.a = M.h1;
      p.lda = H;
      p.seg[0] = seg_bf16(mw.fc_hidden, M.h, H);
      p.nseg = 1;
      p.col0[1] = H;
      pg_gemm(p, 0);
    }
    mtp_merge(M.h, M.e, n, M.Xg);
    // attention hyperconnection: block input (the same kernels / call sequence as Engine::pf_hc, quant = false)
    rms_gemma(M.Xg, n, S, H, H4, H, M.xn, H4, H, nullptr, hc.norm_w.as<float>(), true, c_.eps);
    {
      PgParams d;
      d.M = n;
      d.K = H4;
      d.a = M.xn;
      d.lda = H4;
      d.seg[0] = seg_bf16(hc.down, M.low, LOWRANK);
      d.seg[0].silu4 = 1;
      d.col0[1] = LOWRANK;
      d.nseg = 1;
      if (hc.inject.N) {
        d.seg[1] = seg_bf16(hc.inject, M.inj, 4);
        d.col0[2] = LOWRANK + 4;
        d.nseg = 2;
      }
      d.split_k = 4;
      d.part = M.part;
      pg_gemm(d, 0);
      PgParams u;
      u.M = n;
      u.K = LOWRANK;
      u.a = M.low;
      u.lda = LOWRANK;
      u.seg[0] = seg_bf16(hc.up, nullptr, 0);
      u.nseg = 1;
      u.col0[1] = H4;
      u.epi = PGE_HCMIX;
      u.xn = M.xn;
      u.bi = M.bi;
      u.biq = nullptr;
      u.bis = nullptr;
      u.ldbis = 64;
      pg_gemm(u, 0);
    }
    // k | v | indexer projections of the block input (BF16 weights, BF16 activations as in the reference qsa for the MTP layer)
    {
      PgParams p;
      p.M = n;
      p.K = H;
      p.a = M.bi;
      p.lda = H;
      p.seg[0] = seg_bf16(q.k, M.kvi, LDKVI);
      p.seg[1] = seg_bf16(q.v, M.kvi + 512, LDKVI);
      p.seg[2] = seg_bf16(q.idx, M.kvi + 1024, LDKVI);
      p.nseg = 3;
      p.col0[1] = 512;
      p.col0[2] = 1024;
      p.col0[3] = 1664;
      pg_gemm(p, 0);
    }
    PfMtpKv kv{};
    kv.kvi = M.kvi;
    kv.ld = LDKVI;
    kv.k_norm = q.k_norm.as<bf16>();
    kv.rope_cs = ph.rope;
    kv.pos0 = pos0 + r0;
    kv.T = n;
    kv.eps = c_.eps;
    kv.fp8 = kv_fp8_;
    kv.kscale = q.k_scale;
    kv.vscale = q.v_scale;
    kv.kc = c.kc.ptr;
    kv.vc = c.vc.ptr;
    kv.rawc = c.raw.as<bf16>();
    pf_mtp_kv_prepare(kv, 0);
  }
  c.len = pos0 + m;
  cudaEventRecord(ev.b, 0);
  M.evs.push_back(ev);
  M.rows += m;
  M.chunks += 1;
}

void Engine::mtp_pf_begin_stats() {
  if (!mpf_) mpf_ = std::make_shared<MtpPf>();
  MtpPf& M = *mpf_;
  M.drop_events();
  M.ms_main = M.ms_mtp_host = 0;
  M.rows = M.chunks = 0;
  M.fast_used = false;
}

std::map<std::string, double> Engine::mtp_pf_info() {
  std::map<std::string, double> r;
  if (!mpf_) return r;
  MtpPf& M = *mpf_;
  CUDA_CHECK(cudaDeviceSynchronize());
  double gpu = 0;
  for (auto& v : M.evs) {
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, v.a, v.b));
    gpu += ms;
  }
  r["rows"] = M.rows;
  r["chunks"] = M.chunks;
  r["fast"] = M.fast_used ? 1.0 : 0.0;
  r["ms_mtp_gpu"] = gpu;           // fast path: GPU time of the drafter chunks (events)
  r["ms_mtp_host"] = M.ms_mtp_host;  // reference path: host wall time of mtp_forward over the prompt rows
  r["ms_main_host"] = M.ms_main;   // host wall time of the main prefill chunks
  return r;
}

void Engine::mtp_pf_note(double ms_main, double ms_mtp_host, bool fast) {
  if (!mpf_) mpf_ = std::make_shared<MtpPf>();
  mpf_->ms_main += ms_main;
  mpf_->ms_mtp_host += ms_mtp_host;
  if (fast) mpf_->fast_used = true;
}

void Engine::mtp_pf_set_sample(const std::vector<uint16_t>& smp) {
  if (!mpf_) mpf_ = std::make_shared<MtpPf>();
  mpf_->last_sample = smp;
}

std::vector<uint16_t> Engine::mtp_last_sample() {
  if (!mpf_) return {};
  return mpf_->last_sample;
}

// Rows [0, n) of the MTP layer's stored state: which 0 = K [n][512] (bf16 bits; e4m3 bytes widened when the KV is fp8), 1 = V [n][512], 2 = raw indexer key [n][128].
std::vector<uint16_t> Engine::mtp_state_rows(int which, int n) {
  AttnCache& c = kv_.at(c_.n_layers);
  if (n > c.len) throw std::runtime_error("mtp_state_rows: only " + std::to_string(c.len) + " rows");
  CUDA_CHECK(cudaDeviceSynchronize());
  const size_t cnt = (size_t)n * (which == 2 ? 128 : 512);
  std::vector<uint16_t> out(cnt);
  if (which == 2) {
    CUDA_CHECK(cudaMemcpy(out.data(), c.raw.ptr, cnt * 2, cudaMemcpyDeviceToHost));
  } else if (kv_fp8_) {
    std::vector<uint8_t> b(cnt);
    CUDA_CHECK(cudaMemcpy(b.data(), which == 0 ? c.kc.ptr : c.vc.ptr, cnt, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < cnt; ++i) out[i] = b[i];
  } else {
    CUDA_CHECK(cudaMemcpy(out.data(), which == 0 ? c.kc.ptr : c.vc.ptr, cnt * 2, cudaMemcpyDeviceToHost));
  }
  return out;
}

}  // namespace q4m
