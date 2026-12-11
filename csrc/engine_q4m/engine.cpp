#include "engine_q4m/engine.hpp"
#include "engine_q4m/tc_rows.hpp"  // TC1
#include "engine_q4m/fast.hpp"
#include "engine_q4m/ple_q4m_stage.hpp"  // PLE offload (ple_q4m_stage.cpp)
#include "engine_q4m/vis_q4m.hpp"  // phase V

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace q4m {
namespace {
std::string lname(int L, const char* tail) {
  char b[64];
  std::snprintf(b, sizeof b, "L%02d.%s", L, tail);
  return b;
}
template <class T>
T* dup(const std::vector<T>& v, void* dst) {
  CUDA_CHECK(cudaMemcpy(dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return static_cast<T*>(dst);
}
}  // namespace

void* Engine::Arena::get(size_t bytes) {
  size_t a = (bytes + 255) & ~size_t(255);
  if (off + a > buf.bytes) throw std::runtime_error("q4m arena exhausted (increase arena_mib or reduce the chunk)");
  void* p = static_cast<char*>(buf.ptr) + off;
  off += a;
  return p;
}

Engine::Engine(const std::string& model_dir, const EngineConfig& cfg) : cfg_(cfg) {
  auto m = SafetensorsModel::open(model_dir);
  c_ = ModelConfig::from_json(m->config());
  EngineOpts o;
  o.layers = cfg.layers;
  o.load_ple = cfg.load_ple;
  o.load_mtp = cfg.load_mtp;
  o.load_experts = cfg.load_experts;
  o.load_lm_head = cfg.load_lm_head;
  o.verify = cfg.verify;
  // ---- PLE offload: a missing / unverified / foreign sidecar fails here, before the minutes of weight loading; disk mode does not load the table
  ple_preflight(model_dir);
  o.ple_table = cfg.ngram_mode != 2;
  // ---- end PLE offload
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  try {
    rep_ = load_engine_weights(model_dir, o, w_, s);
  } catch (...) {
    cudaStreamDestroy(s);  // review 4 (H8)
    throw;
  }
  cudaStreamDestroy(s);
  if (!rep_.ok()) throw std::runtime_error("q4m weight load failed (see load_report)");
  // review 4 (H8): a throw below skips ~Engine: the process-wide repacked copies and the PLE store are released here (the repack registry would otherwise refuse every later Engine)
  bool tc_mine = false, ple_mine = false;
  try {
  dq_init();  // DQ: the drafter's compressed copies (env switches, default off)
  if (tc_rows_on()) {  // TC1: the main model's weights (not the drafters') run on the tensor-core row kernels
    if (tc_repack_any()) throw std::runtime_error("TC2: a previous Engine of this process still owns repacked weight copies (one Engine per process with DGXI_TC_REPACK)");
    tc_mine = true;
    if (tc_repack_on()) {  // TC2: refuse before copying what cannot fit: copies (about 3 GiB dense, 0.4 GiB per MoE layer with =2) + the arena + the 4 GiB reserve of mem_guard
      size_t need = 3ull << 30;
      if (tc_repack_experts_on())
        for (const LayerW& lw : w_.layers)
          if (lw.loaded && lw.moe.w13.ptr) need += (size_t)NE * 1024 * 1024 + (size_t)NE * 2048 * 256;
      need += (size_t)cfg.arena_mib << 20;
      FILE* mf = std::fopen("/proc/meminfo", "r");
      size_t kb = 0;
      char ln[256];
      if (mf) {
        while (std::fgets(ln, sizeof ln, mf))
          if (std::sscanf(ln, "MemAvailable: %zu kB", &kb) == 1) break;
        std::fclose(mf);
      }
      if (kb && kb * 1024 < need + (4ull << 30))
        throw std::runtime_error("TC2: DGXI_TC_REPACK needs about " + std::to_string((need >> 30) + 4) + " GiB (copies + arena + 4 GiB reserve) but only " + std::to_string((kb * 1024) >> 30) +
                                 " GiB are available");
    }
    auto lin = [](const Linear& l) { tc_register(l.w.ptr); };
    // TC2: load-time fragment repack (DGXI_TC_REPACK=1; =2 adds the experts below) of the matrices the direct kernels stream: dense linears, lm_head, PLE key / value (not the router, which
    // has too few tiles to stream, nor the routed experts)
    auto rpk = [&](const Linear& l) {
      if (tc_repack_on() && l.w.ptr && l.N > 0) tc_repack(l.w.ptr, l.N, l.fmt == WFmt::MXFP8 ? l.K : 2 * l.K, 0);
    };
    for (const LayerW& lw : w_.layers) {
      if (!lw.loaded) continue;
      tc_register(lw.attn_hc.down.w.ptr);
      tc_register(lw.mlp_hc.down.w.ptr);
      for (const HcW* h : {&lw.attn_hc, &lw.mlp_hc})
        for (const Linear* l : {&h->down, &h->inject, &h->up}) rpk(*l);
      if (lw.is_attn) {
        for (const Linear* l : {&lw.qsa.q, &lw.qsa.k, &lw.qsa.v, &lw.qsa.o, &lw.qsa.idx}) lin(*l), rpk(*l);
      } else {
        for (const Linear* l : {&lw.gdn.qkv, &lw.gdn.z, &lw.gdn.out, &lw.gdn.a, &lw.gdn.b}) lin(*l), rpk(*l);
      }
      lin(lw.moe.router);
      lin(lw.moe.shared_gate);
      tc_register(lw.moe.w13.ptr);
      if (tc_repack_experts_on() && lw.moe.w13.ptr && lw.moe.w2.ptr) {  // TC2: the routed experts' gate / up and down matrices (about 400 MB per layer)
        tc_repack(lw.moe.w13.ptr, NE * 1024, 1024, 0);
        tc_repack(lw.moe.w2.ptr, NE * 2048, 256, 0);
      }
    }
    tc_register(w_.final_hc.down.w.ptr);
    rpk(w_.final_hc.down);
    rpk(w_.final_hc.up);
    lin(w_.lm_head);
    lin(w_.ple.key);
    lin(w_.ple.value);
    rpk(w_.lm_head);
    rpk(w_.ple.key);
    rpk(w_.ple.value);
    if (tc_repack_on()) {
      long bad = 0;
      if (const char* e = std::getenv("DGXI_TC_REPACK_CHECK"); e && e[0] == '1') {  // every byte of every copy against the checkpoint (inverse mapping)
        for (const LayerW& lw : w_.layers) {
          if (!lw.loaded) continue;
          for (const Linear* l : {&lw.qsa.q, &lw.qsa.k, &lw.qsa.v, &lw.qsa.o, &lw.qsa.idx, &lw.gdn.qkv, &lw.gdn.z, &lw.gdn.out, &lw.gdn.a, &lw.gdn.b})
            if (long b = tc_repack_verify(l->w.ptr); b > 0) bad += b;
        }
        for (const LayerW& lw : w_.layers) {
          if (!lw.loaded) continue;
          for (const HcW* h : {&lw.attn_hc, &lw.mlp_hc})
            for (const Linear* l : {&h->down, &h->inject, &h->up})
              if (long b = tc_repack_verify(l->w.ptr); b > 0) bad += b;
        }
        for (const Linear* l : {&w_.final_hc.down, &w_.final_hc.up})
          if (long b = tc_repack_verify(l->w.ptr); b > 0) bad += b;
        if (tc_repack_experts_on())
          for (const LayerW& lw : w_.layers) {
            if (!lw.loaded || !lw.moe.w13.ptr) continue;
            if (long b = tc_repack_verify(lw.moe.w13.ptr); b > 0) bad += b;
            if (long b = tc_repack_verify(lw.moe.w2.ptr); b > 0) bad += b;
          }
        for (const Linear* l : {&w_.lm_head, &w_.ple.key, &w_.ple.value})
          if (long b = tc_repack_verify(l->w.ptr); b > 0) bad += b;
        std::fprintf(stderr, "[tc-rows] repack check: %ld differing bytes\n", bad);
        if (bad) throw std::runtime_error("tc repack check failed");
      }
      std::fprintf(stderr, "[tc-rows] DGXI_TC_REPACK=%d: %.2f GiB repacked weight copies, %.0f ms\n", tc_repack_experts_on() ? 2 : 1, (double)tc_repack_bytes() / (1024.0 * 1024 * 1024), tc_repack_ms());
    }
    tc_rows_warm();
    std::fprintf(stderr, "[tc-rows] DGXI_TC_ROWS=1: main-model GEMV / HC / MoE on the row-invariant tensor-core kernels\n");
  }
  ple_open_store(model_dir);  // PLE offload: the sidecar's identity is checked against the loaded checkpoint before anything is served
  ple_mine = true;
  arena_.buf = DeviceBuffer::alloc(cfg.arena_mib << 20);
  kv_fp8_ = cfg.kv_fp8;
  moe_mode_ = cfg.moe_mode;
  // per-layer expert scalars on the host
  for (int L = 0; L < c_.n_layers; ++L) {
    if (!w_.layers[L].loaded || !w_.layers[L].moe.ws2.ptr) continue;
    std::vector<float> h((size_t)NE * 3);
    CUDA_CHECK(cudaMemcpy(h.data(), w_.layers[L].moe.ws2.ptr, h.size() * 4, cudaMemcpyDeviceToHost));
    ws2_[L] = std::move(h);
  }
  // state
  for (int L = 0; L < c_.n_layers; ++L) {
    if (!w_.layers[L].loaded) continue;
    if (w_.layers[L].is_attn) {
      AttnCache& k = kv_[L];
      k.kc = DeviceBuffer::alloc((size_t)cfg.max_seq * NKV * HD * 2);
      k.vc = DeviceBuffer::alloc((size_t)cfg.max_seq * NKV * HD * 2);
      k.raw = DeviceBuffer::alloc((size_t)cfg.max_seq * IDX_D * 2);
    } else {
      GdnState& g = gdn_[L];
      g.hist = DeviceBuffer::alloc((size_t)3 * GDN_C * 2);
      g.S = DeviceBuffer::alloc((size_t)GDN_NV * 128 * 128 * 4);
    }
  }
  if (w_.mtp.loaded) {
    AttnCache& k = kv_[c_.n_layers];
    k.kc = DeviceBuffer::alloc((size_t)cfg.max_seq * NKV * HD * 2);
    k.vc = DeviceBuffer::alloc((size_t)cfg.max_seq * NKV * HD * 2);
    k.raw = DeviceBuffer::alloc((size_t)cfg.max_seq * IDX_D * 2);
  }
  ple_hist_ = DeviceBuffer::alloc((size_t)9 * H4 * 2);
  screen_build();  // SH2: the INT8 screening copy of the lm_head (default on; DGXI_SCREEN_HEAD=0 disables)
  if (cfg.load_vision) vis_ = std::make_unique<VisionTower>(model_dir);  // phase V
  reset();
  } catch (...) {
    if (tc_mine) tc_repack_free_all();
    if (ple_mine) ple_close_store();
    throw;
  }
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  screen_report();  // SH2: the screening head's counters (stderr, only when it was used)
  for (auto& kv : bgraphs_) cudaGraphExecDestroy(kv.second);  // review 3 (q10 H12): the batched verify graphs
  bgraphs_.clear();
  if (tc_rows_on()) tc_repack_free_all();  // TC2: the repacked weight copies and the registry
  ple_close_store();  // PLE offload: bounded shutdown of the sidecar reader (a stalled disk must not hold docker stop)
}

void Engine::reset() {
  for (auto& [L, g] : gdn_) {
    CUDA_CHECK(cudaMemset(g.hist.ptr, 0, g.hist.bytes));
    CUDA_CHECK(cudaMemset(g.S.ptr, 0, g.S.bytes));
  }
  for (auto& [L, k] : kv_)
    if (L != c_.n_layers) k.len = 0;
  CUDA_CHECK(cudaMemset(ple_hist_.ptr, 0, ple_hist_.bytes));
  ple_ctx_[0] = ple_ctx_[1] = c_.eos;
  pos_ = 0;
  taps_.clear();
  vis_seq_clear();  // phase V: a new sequence is text-only until pf_start says otherwise
}
void Engine::mtp_reset() {
  auto it = kv_.find(c_.n_layers);
  if (it != kv_.end()) it->second.len = 0;
}

void Engine::tap(const std::string& name, const void* d, const char* dtype, std::vector<int64_t> shape) {
  if (!tap_) return;
  size_t n = 1;
  for (auto s : shape) n *= (size_t)s;
  size_t el = !std::strcmp(dtype, "bf16") ? 2 : !std::strcmp(dtype, "i64") ? 8 : !std::strcmp(dtype, "u8") ? 1 : 4;
  HostTensor h;
  h.dtype = dtype;
  h.shape = std::move(shape);
  h.data.resize(n * el);
  CUDA_CHECK(cudaMemcpy(h.data.data(), d, n * el, cudaMemcpyDeviceToHost));
  taps_[name] = std::move(h);
}
void Engine::tap_kv(const std::string& name, const bf16* key, const bf16* value, int T) {
  if (!tap_) return;
  HostTensor h;
  h.dtype = "bf16";
  h.shape = {T, H4 + H};
  h.data.resize((size_t)T * (H4 + H) * 2);
  std::vector<uint16_t> k((size_t)T * H4), v((size_t)T * H);
  CUDA_CHECK(cudaMemcpy(k.data(), key, k.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(v.data(), value, v.size() * 2, cudaMemcpyDeviceToHost));
  uint16_t* o = reinterpret_cast<uint16_t*>(h.data.data());
  for (int t = 0; t < T; ++t) {
    std::memcpy(o + (size_t)t * (H4 + H), k.data() + (size_t)t * H4, H4 * 2);
    std::memcpy(o + (size_t)t * (H4 + H) + H4, v.data() + (size_t)t * H, H * 2);
  }
  taps_[name] = std::move(h);
}
std::map<std::string, HostTensor> Engine::take_taps() {
  std::map<std::string, HostTensor> r;
  r.swap(taps_);
  return r;
}

// ------------------------------------------------------------------------------------------------------------ HC
Engine::HcOut Engine::hc_mix(const HcW& w, const bf16* X, int T, bool inject, const std::string& pfx) {
  HcOut o;
  o.xn = A<bf16>((size_t)T * H4);
  rms_gemma(X, T, S, H, H4, H, o.xn, H4, H, nullptr, w.norm_w.as<float>(), true, c_.eps);
  bf16* d = A<bf16>((size_t)T * LOWRANK);
  gemm_bf16(o.xn, T, w.down.w.as<bf16>(), LOWRANK, H4, d);
  o.low = A<bf16>((size_t)T * LOWRANK);
  hc_silu_low(d, (long)T * LOWRANK, o.low);
  bf16* g = A<bf16>((size_t)T * H4);
  gemm_bf16(o.low, T, w.up.w.as<bf16>(), H4, LOWRANK, g);
  o.blk = A<bf16>((size_t)T * H);
  hc_block(g, o.xn, T, o.blk);
  if (inject) {
    o.inj = A<bf16>((size_t)T * S);
    gemm_bf16(o.xn, T, w.inject.w.as<bf16>(), S, H4, o.inj);
  }
  tap(pfx + ".xn", o.xn, "bf16", {T, H4});
  tap(pfx + ".lowrank", o.low, "bf16", {T, LOWRANK});
  tap(pfx + ".block_input", o.blk, "bf16", {T, H});
  if (inject) tap(pfx + ".inj_logits", o.inj, "bf16", {T, S});
  return o;
}

bf16* Engine::mixer_out(const HcW& hc, const bf16* X, int T, const std::string& pfx) {
  HcOut o = hc_mix(hc, X, T, false, pfx);
  return o.blk;
}

// ----------------------------------------------------------------------------------------------------------- GDN
bf16* Engine::gdn(int L, const LayerW& lw, const bf16* x, int T, const std::string& pfx) {
  const GdnW& g = lw.gdn;
  GdnState& st = gdn_.at(L);
  bf16* xq = A<bf16>((size_t)T * H);
  mx_qdq(x, T, H, xq);
  bf16* qkv = A<bf16>((size_t)T * GDN_C);
  gemm_mxfp8(xq, T, g.qkv.w.as<uint8_t>(), g.qkv.scale.as<uint8_t>(), GDN_C, H, qkv);
  bf16* z = A<bf16>((size_t)T * 4096);
  gemm_mxfp8(xq, T, g.z.w.as<uint8_t>(), g.z.scale.as<uint8_t>(), 4096, H, z);
  bf16* b = A<bf16>((size_t)T * GDN_NV);
  bf16* a = A<bf16>((size_t)T * GDN_NV);
  gemm_bf16(x, T, g.b.w.as<bf16>(), GDN_NV, H, b);
  gemm_bf16(x, T, g.a.w.as<bf16>(), GDN_NV, H, a);
  tap(pfx + ".gdn.qkv", qkv, "bf16", {T, GDN_C});
  bf16* conv = A<bf16>((size_t)T * GDN_C);
  bf16* nh = A<bf16>((size_t)3 * GDN_C);
  gdn_conv(qkv, st.hist.as<bf16>(), g.conv_w.as<bf16>(), T, conv, nh);
  CUDA_CHECK(cudaMemcpy(st.hist.ptr, nh, st.hist.bytes, cudaMemcpyDeviceToDevice));
  tap(pfx + ".gdn.conv_out", conv, "bf16", {T, GDN_C});
  bf16* core = A<bf16>((size_t)T * 4096);
  if (gdn_fast_rec_) {
    CUDA_CHECK(cudaDeviceSynchronize());
    gdn_rec_seq(conv, a, b, g.A_log.as<float>(), g.dt_bias.as<float>(), st.S.as<float>(), T, core, 0);
    CUDA_CHECK(cudaGetLastError());
  } else {
    gdn_rec(conv, a, b, g.A_log.as<float>(), g.dt_bias.as<float>(), st.S.as<float>(), T, core);
  }
  tap(pfx + ".gdn.core_out_prenorm", core, "bf16", {T, 4096});
  bf16* y = A<bf16>((size_t)T * 4096);
  gdn_gate_norm(core, z, g.norm_w.as<bf16>(), T, c_.eps, y);
  tap(pfx + ".gdn.out_proj_in", y, "bf16", {T, 4096});
  bf16* yq = A<bf16>((size_t)T * 4096);
  mx_qdq(y, T, 4096, yq);
  bf16* out = A<bf16>((size_t)T * H);
  gemm_mxfp8(yq, T, g.out.w.as<uint8_t>(), g.out.scale.as<uint8_t>(), H, 4096, out);
  return out;
}

// ----------------------------------------------------------------------------------------------------------- QSA
bf16* Engine::qsa(int L, const LayerW& lw, bool mtp, const bf16* x, int T, int pos0, const std::string& pfx) {
  const QsaW& q = lw.qsa;
  AttnCache& c = kv_.at(mtp ? c_.n_layers : L);
  if (c.len != pos0) throw std::runtime_error("q4m qsa: KV length " + std::to_string(c.len) + " != pos0 " + std::to_string(pos0));
  if (pos0 + T > live_cap()) throw std::runtime_error("q4m qsa: max_seq exceeded");
  const bool fp8 = kv_fp8_;
  auto proj = [&](const Linear& l, const bf16* in_q, int N, int K) {
    bf16* o = A<bf16>((size_t)T * N);
    if (l.fmt == WFmt::MXFP8) gemm_mxfp8(in_q, T, l.w.as<uint8_t>(), l.scale.as<uint8_t>(), N, K, o);
    else gemm_bf16(in_q, T, l.w.as<bf16>(), N, K, o);
    return o;
  };
  const bf16* xq = x;
  if (q.q.fmt == WFmt::MXFP8) {
    bf16* t = A<bf16>((size_t)T * H);
    mx_qdq(x, T, H, t);
    xq = t;
  }
  bf16* qg = proj(q.q, xq, NQ * HD * 2, H);
  bf16* k = proj(q.k, xq, NKV * HD, H);
  bf16* v = proj(q.v, xq, NKV * HD, H);
  bf16* iq = A<bf16>((size_t)T * (IDX_H + 1) * IDX_D);
  gemm_bf16(x, T, q.idx.w.as<bf16>(), (IDX_H + 1) * IDX_D, H, iq);
  bf16* qn = A<bf16>((size_t)T * NQ * HD);
  rms_gemma(qg, T, NQ, HD, (long)NQ * HD * 2, 2 * HD, qn, (long)NQ * HD, HD, q.q_norm.as<bf16>(), nullptr, false, c_.eps);
  bf16* kn = A<bf16>((size_t)T * NKV * HD);
  rms_gemma(k, T, NKV, HD, (long)NKV * HD, HD, kn, (long)NKV * HD, HD, q.k_norm.as<bf16>(), nullptr, false, c_.eps);
  vis_rope(qn, T, NQ, (long)NQ * HD, HD, pos0, 1);  // phase V: rope() for a text-only sequence
  vis_rope(kn, T, NKV, (long)NKV * HD, HD, pos0, 1);
  bf16* gate = A<bf16>((size_t)T * NQ * HD);
  split_gate(qg, T, gate);
  tap(pfx + ".attn.q", qn, "bf16", {T, NQ, HD});
  tap(pfx + ".attn.gate", gate, "bf16", {T, NQ, HD});
  tap(pfx + ".attn.k", kn, "bf16", {T, NKV, HD});
  tap(pfx + ".attn.v", v, "bf16", {T, NKV, HD});
  bf16* iqq = A<bf16>((size_t)T * IDX_H * IDX_D);
  rms_gemma(iq, T, IDX_H, IDX_D, (IDX_H + 1) * IDX_D, IDX_D, iqq, IDX_H * IDX_D, IDX_D, q.iq_norm.as<bf16>(), nullptr, false, c_.eps);
  vis_rope(iqq, T, IDX_H, IDX_H * IDX_D, IDX_D, pos0, 1);
  kv_store(kn, v, iq, T, pos0, fp8, q.k_scale, q.v_scale, c.kc.ptr, c.vc.ptr, c.raw.as<bf16>());
  c.len = pos0 + T;
  const int Tk = pos0 + T, nb = Tk / IDX_G;
  bf16* kb = nullptr;
  if (nb > 0) {
    bf16* pool = A<bf16>((size_t)nb * IDX_D);
    idx_pool(c.raw.as<bf16>(), nb, pool);
    kb = A<bf16>((size_t)nb * IDX_D);
    rms_gemma(pool, nb, 1, IDX_D, IDX_D, 0, kb, IDX_D, 0, q.ik_norm.as<bf16>(), nullptr, false, c_.eps);
    vis_rope(kb, nb, 1, IDX_D, 0, 0, IDX_G);  // rope at the position of the first key of each group
  }
  const float scale = (float)(0.0625 * (fp8 ? (double)q.k_scale : 1.0));
  const float vs = fp8 ? q.v_scale : 1.0f;
  bf16* o = A<bf16>((size_t)T * NQ * HD);
  const int CH = 128;
  for (int t0 = 0; t0 < T; t0 += CH) {
    const int n = std::min(CH, T - t0);
    const size_t mark = arena_.off;
    const size_t nbm = (size_t)std::max(nb, 1);
    uint8_t* sel = A<uint8_t>((size_t)n * nbm);
    float* sc = A<float>((size_t)n * nbm);
    idx_scores(iqq + (size_t)t0 * IDX_H * IDX_D, n, pos0 + t0, kb, nb, sc);
    idx_select(sc, n, pos0 + t0, nb, sel);
    float* scores = A<float>((size_t)n * NQ * Tk);
    attn_scores(qn + (size_t)t0 * NQ * HD, n, pos0 + t0, c.kc.ptr, sel, nb, Tk, scale, fp8, scores);
    attn_softmax(scores, n * NQ, Tk);
    attn_pv(scores, n, Tk, c.vc.ptr, fp8, vs, gate + (size_t)t0 * NQ * HD, o + (size_t)t0 * NQ * HD);
    arena_.off = mark;
  }
  tap(pfx + ".attn.o_proj_in", o, "bf16", {T, NQ * HD});
  bf16* out = A<bf16>((size_t)T * H);
  if (q.o.fmt == WFmt::MXFP8) {
    bf16* oq = A<bf16>((size_t)T * NQ * HD);
    mx_qdq(o, T, NQ * HD, oq);
    gemm_mxfp8(oq, T, q.o.w.as<uint8_t>(), q.o.scale.as<uint8_t>(), H, NQ * HD, out);
  } else {
    gemm_bf16(o, T, q.o.w.as<bf16>(), H, NQ * HD, out);
  }
  return out;
}

// ----------------------------------------------------------------------------------------------------------- MoE
Engine::MoeOut Engine::moe_dev(const LayerW& lw, bool mtp, const bf16* x, int T, const std::string& pfx) {
  const MoeW& m = lw.moe;
  MoeOut out;
  bf16* logits = A<bf16>((size_t)T * NE);
  gemm_bf16(x, T, m.router.w.as<bf16>(), NE, H, logits);
  tap(pfx + ".router_logits", logits, "bf16", {T, NE});
  int32_t* ids = A<int32_t>((size_t)T * TOPK);
  float* wts = A<float>((size_t)T * TOPK);
  router_topk(logits, T, ids, wts);
  tap(pfx + ".router_topk_ids", ids, "i32", {T, TOPK});
  tap(pfx + ".router_topk_weights", wts, "f32", {T, TOPK});
  std::vector<int32_t> ids_h((size_t)T * TOPK);
  std::vector<float> w_h((size_t)T * TOPK);
  CUDA_CHECK(cudaMemcpy(ids_h.data(), ids, ids_h.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(w_h.data(), wts, w_h.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<std::vector<int32_t>> rows(NE);
  std::vector<std::vector<float>> rw(NE);
  for (int t = 0; t < T; ++t)
    for (int r = 0; r < TOPK; ++r) {
      rows[ids_h[(size_t)t * TOPK + r]].push_back(t);
      rw[ids_h[(size_t)t * TOPK + r]].push_back(w_h[(size_t)t * TOPK + r]);
    }
  float* acc = A<float>((size_t)T * H);
  CUDA_CHECK(cudaMemset(acc, 0, (size_t)T * H * 4));
  const std::vector<float>* ws2 = nullptr;
  if (!mtp) {
    ws2 = &ws2_.at(lw.idx);
    if (m.in_host.size() != (size_t)NE * 3) throw std::runtime_error("expert input scales not loaded");
  }
  for (int e = 0; e < NE; ++e) {  // ascending expert id: the same accumulation order as the Python reference
    const int R = (int)rows[e].size();
    if (!R) continue;
    const size_t mark = arena_.off;
    int32_t* rd = A<int32_t>(R);
    float* wd = A<float>(R);
    dup(rows[e], rd);
    dup(rw[e], wd);
    bf16* o = A<bf16>((size_t)R * H);
    bf16* y = A<bf16>((size_t)R * 2 * INTER);
    bf16* h = A<bf16>((size_t)R * INTER);
    if (!mtp) {
      const double in_g = m.in_host[e * 3 + 0], in_d = m.in_host[e * 3 + 2];
      const float gs1 = (float)(1.0 / in_g), gs2 = (float)(1.0 / in_d);
      const float al1 = (float)((double)(*ws2)[e * 3 + 0] * in_g), al2 = (float)((double)(*ws2)[e * 3 + 2] * in_d);
      uint8_t* ac = A<uint8_t>((size_t)R * (H / 2));
      uint8_t* as = A<uint8_t>((size_t)R * (H / 16));
      nvfp4_quant(x, rd, R, H, gs1, ac, as);
      const uint8_t* w13 = m.w13.as<uint8_t>() + (size_t)e * 2 * INTER * (H / 2);
      const uint8_t* s13 = m.s13.as<uint8_t>() + (size_t)e * 2 * INTER * (H / 16);
      const uint8_t* w2 = m.w2.as<uint8_t>() + (size_t)e * H * (INTER / 2);
      const uint8_t* s2 = m.s2.as<uint8_t>() + (size_t)e * H * (INTER / 16);
      if (moe_mode_ == 0) fp4_gemm_mma(ac, as, R, w13, s13, 2 * INTER, H, al1, y);
      else fp4_gemm_emu(ac, as, R, w13, s13, 2 * INTER, H, al1, y);
      moe_act(y, R, h);
      uint8_t* hc = A<uint8_t>((size_t)R * (INTER / 2));
      uint8_t* hs = A<uint8_t>((size_t)R * (INTER / 16));
      nvfp4_quant(h, nullptr, R, INTER, gs2, hc, hs);
      if (moe_mode_ == 0) fp4_gemm_mma(hc, hs, R, w2, s2, H, INTER, al2, o);
      else fp4_gemm_emu(hc, hs, R, w2, s2, H, INTER, al2, o);
    } else {
      bf16* xe = A<bf16>((size_t)R * H);
      gather_rows(x, rd, R, H, xe);
      gemm_bf16(xe, R, m.mtp_gate_up.as<bf16>() + (size_t)e * 2 * INTER * H, 2 * INTER, H, y);
      moe_act(y, R, h);
      gemm_bf16(h, R, m.mtp_down.as<bf16>() + (size_t)e * H * INTER, H, INTER, o);
    }
    moe_accum(o, rd, wd, R, acc);
    CUDA_CHECK(cudaDeviceSynchronize());
    arena_.off = mark;
  }
  out.routed = A<bf16>((size_t)T * H);
  f32_to_bf16(acc, (long)T * H, out.routed);
  tap(pfx + ".moe.routed", out.routed, "bf16", {T, H});
  // shared expert (BF16): bf16 silu rounded, bf16 product
  bf16* g = A<bf16>((size_t)T * INTER);
  bf16* u = A<bf16>((size_t)T * INTER);
  gemm_bf16(x, T, m.sh_gate.w.as<bf16>(), INTER, H, g);
  gemm_bf16(x, T, m.sh_up.w.as<bf16>(), INTER, H, u);
  bf16* sh = A<bf16>((size_t)T * INTER);
  shared_act(g, u, (long)T * INTER, sh);
  out.shared = A<bf16>((size_t)T * H);
  gemm_bf16(sh, T, m.sh_down.w.as<bf16>(), H, INTER, out.shared);
  out.gl = A<bf16>((size_t)T);
  gemm_bf16(x, T, m.shared_gate.w.as<bf16>(), 1, H, out.gl);
  tap(pfx + ".moe.shared_raw", out.shared, "bf16", {T, H});
  tap(pfx + ".moe.shared_gate_logit", out.gl, "bf16", {T, 1});
  return out;
}

// ----------------------------------------------------------------------------------------------------------- PLE
namespace {
int64_t pymod(int64_t a, int64_t m) {
  int64_t r = a % m;
  return r < 0 ? r + m : r;
}
}  // namespace

void Engine::ple(bf16* X, int T, const std::vector<int64_t>& ids) {
  const PleW& p = w_.ple;
  if (!p.loaded) throw std::runtime_error("PLE not loaded");
  // hashed row ids (segment reset at EOS; context = last two tokens of the previous chunk)
  const int n = T + 2;
  std::vector<int64_t> full(n);
  full[0] = ple_ctx_[0];
  full[1] = ple_ctx_[1];
  for (int i = 0; i < T; ++i) full[2 + i] = ids[i];
  std::vector<int64_t> seg(n);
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
  int64_t* gd = A<int64_t>(gid.size());
  dup(gid, gd);
  tap("ple.in", X, "bf16", {T, H4});
  tap("ple.ids", gd, "i64", {T, 16});
  bf16* rows = A<bf16>((size_t)T * H);
  if (ple_) {  // PLE offload: the rows come from the sidecar (staged in sub-chunks); the staged-row check is read before the result is used
    ple_clear_err();
    ple_ref_lookup(gid, gd, T, rows);
    ple_check_now();
  } else {
    ple_lookup(p.rows.as<uint8_t>(), gd, T * 16, p.scale, rows);
  }
  tap("ple.ngram_embedding", rows, "bf16", {T, H});
  bf16* key = A<bf16>((size_t)T * H4);
  bf16* val = A<bf16>((size_t)T * H);
  gemm_bf16(rows, T, p.key.w.as<bf16>(), H4, H, key);
  gemm_bf16(rows, T, p.value.w.as<bf16>(), H, H, val);
  tap_kv("ple.kv_proj", key, val, T);
  bf16* key_n = A<bf16>((size_t)T * H4);
  bf16* q_n = A<bf16>((size_t)T * H4);
  rms_gemma(key, T, S, H, H4, H, key_n, H4, H, nullptr, p.norm_key.as<float>(), true, c_.eps);
  rms_gemma(X, T, S, H, H4, H, q_n, H4, H, nullptr, p.norm_query.as<float>(), true, c_.eps);
  bf16* gv = A<bf16>((size_t)T * H4);
  ple_gate(key_n, q_n, val, T, gv);
  bf16* gvn = A<bf16>((size_t)T * H4);
  rms_gemma(gv, T, S, H, H4, H, gvn, H4, H, nullptr, p.norm_conv.as<float>(), true, c_.eps);
  bf16* od = A<bf16>((size_t)T * H4);
  bf16* nh = A<bf16>((size_t)9 * H4);
  ple_conv(gv, gvn, ple_hist_.as<bf16>(), p.conv_w.as<bf16>(), X, T, od, X, nh);
  CUDA_CHECK(cudaMemcpy(ple_hist_.ptr, nh, ple_hist_.bytes, cudaMemcpyDeviceToDevice));
  tap("ple.out_delta", od, "bf16", {T, H4});
  tap("ple.out", X, "bf16", {T, H4});
}

// --------------------------------------------------------------------------------------------------------- layers
void Engine::layer_dev(int L, bf16* X, int T, const std::vector<int64_t>& ids, int pos0) {
  const LayerW& lw = lw_of(L);
  if (!lw.loaded) throw std::runtime_error("layer " + std::to_string(L) + " not loaded");
  arena_.off = 0;
  if (L == c_.ple_layer) ple(X, T, ids);
  const std::string P = lname(L, "");
  tap(P + "attn_hc.state_in", X, "bf16", {T, H4});
  HcOut a = hc_mix(lw.attn_hc, X, T, true, P + "attn_hc");
  bf16* out = lw.is_attn ? qsa(L, lw, false, a.blk, T, pos0, P.substr(0, 3)) : gdn(L, lw, a.blk, T, P.substr(0, 3));
  tap(P + "attn.out", out, "bf16", {T, H});
  hc_combine(X, out, a.inj, T, X);
  tap(P + "mlp_hc.state_in", X, "bf16", {T, H4});
  HcOut m = hc_mix(lw.mlp_hc, X, T, true, P + "mlp_hc");
  MoeOut mo = moe_dev(lw, false, m.blk, T, P.substr(0, 3));
  bf16* moe_out = tap_ ? A<bf16>((size_t)T * H) : nullptr;
  hc_combine_moe(X, mo.routed, mo.shared, mo.gl, m.inj, T, X, moe_out);
  if (moe_out) tap(P + "moe.out", moe_out, "bf16", {T, H});
  tap(P + "post_state", X, "bf16", {T, H4});
  CUDA_CHECK(cudaDeviceSynchronize());
}

std::vector<uint16_t> Engine::layer(int L, const std::vector<uint16_t>& Xh, const std::vector<int64_t>& ids, int pos0) {
  const int T = (int)(Xh.size() / H4);
  DeviceBuffer X = DeviceBuffer::alloc(Xh.size() * 2);
  CUDA_CHECK(cudaMemcpy(X.ptr, Xh.data(), Xh.size() * 2, cudaMemcpyHostToDevice));
  layer_dev(L, X.as<bf16>(), T, ids, pos0);
  std::vector<uint16_t> r(Xh.size());
  CUDA_CHECK(cudaMemcpy(r.data(), X.ptr, r.size() * 2, cudaMemcpyDeviceToHost));
  return r;
}

void Engine::moe(int L, const std::vector<uint16_t>& xh, int T, std::vector<uint16_t>& routed, std::vector<uint16_t>& shared, std::vector<uint16_t>& gl) {
  arena_.off = 0;
  DeviceBuffer x = DeviceBuffer::alloc(xh.size() * 2);
  CUDA_CHECK(cudaMemcpy(x.ptr, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
  const bool mtp = L == c_.n_layers;
  MoeOut o = moe_dev(lw_of(L), mtp, x.as<bf16>(), T, mtp ? "mtp" : lname(L, "").substr(0, 3));
  routed.resize((size_t)T * H);
  shared.resize((size_t)T * H);
  gl.resize(T);
  CUDA_CHECK(cudaMemcpy(routed.data(), o.routed, routed.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(shared.data(), o.shared, shared.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(gl.data(), o.gl, gl.size() * 2, cudaMemcpyDeviceToHost));
}

std::vector<uint16_t> Engine::linear(int L, const std::string& which, const std::vector<uint16_t>& xh, int T) {
  const LayerW& lw = lw_of(L);
  const Linear* l = which == "gdn.out" ? &lw.gdn.out : which == "gdn.qkv" ? &lw.gdn.qkv : which == "gdn.z" ? &lw.gdn.z
                    : which == "attn.q" ? &lw.qsa.q : which == "attn.k" ? &lw.qsa.k : which == "attn.v" ? &lw.qsa.v
                    : which == "attn.o" ? &lw.qsa.o : nullptr;
  if (!l) throw std::runtime_error("unknown linear " + which);
  arena_.off = 0;
  DeviceBuffer x = DeviceBuffer::alloc(xh.size() * 2);
  CUDA_CHECK(cudaMemcpy(x.ptr, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
  bf16* y = A<bf16>((size_t)T * l->N);
  if (l->fmt == WFmt::MXFP8) {
    bf16* xq = A<bf16>((size_t)T * l->K);
    mx_qdq(x.as<bf16>(), T, l->K, xq);
    gemm_mxfp8(xq, T, l->w.as<uint8_t>(), l->scale.as<uint8_t>(), l->N, l->K, y);
  } else {
    gemm_bf16(x.as<bf16>(), T, l->w.as<bf16>(), l->N, l->K, y);
  }
  std::vector<uint16_t> r((size_t)T * l->N);
  CUDA_CHECK(cudaMemcpy(r.data(), y, r.size() * 2, cudaMemcpyDeviceToHost));
  return r;
}

void Engine::forward(const std::vector<int64_t>& ids, int start, std::vector<uint16_t>& hidden, std::vector<uint16_t>& X4) {
  const int T = (int)ids.size();
  const int sp = start < 0 ? pos_ : start;
  DeviceBuffer X = DeviceBuffer::alloc((size_t)T * H4 * 2);
  {
    DeviceBuffer idd = DeviceBuffer::alloc((size_t)T * 8);
    CUDA_CHECK(cudaMemcpy(idd.ptr, ids.data(), (size_t)T * 8, cudaMemcpyHostToDevice));
    embed_streams(w_.embed.as<bf16>(), idd.as<int64_t>(), T, X.as<bf16>());
    vis_inject(X.as<bf16>(), sp, T, 0);  // review 4 (H12): image rows take the vision features here as in the fast prefill (no-op for text)
    if (tap_) {
      arena_.off = 0;
      bf16* e = A<bf16>((size_t)T * H);
      gather_embed(w_.embed.as<bf16>(), idd.as<int64_t>(), T, e);
      tap("embed", e, "bf16", {T, H});
    }
  }
  for (int L = 0; L < c_.n_layers; ++L) layer_dev(L, X.as<bf16>(), T, ids, sp);
  arena_.off = 0;
  tap("final.state", X.ptr, "bf16", {T, H4});
  bf16* blk = mixer_out(w_.final_hc, X.as<bf16>(), T, "final");
  tap("final.mixer_out", blk, "bf16", {T, H});
  hidden.resize((size_t)T * H);
  X4.resize((size_t)T * H4);
  CUDA_CHECK(cudaMemcpy(hidden.data(), blk, hidden.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(X4.data(), X.ptr, X4.size() * 2, cudaMemcpyDeviceToHost));
  pos_ = sp + T;
}

std::vector<uint16_t> Engine::logits(const std::vector<uint16_t>& hh, int R) {
  std::vector<uint16_t> out((size_t)R * VOCAB);
  const int CH = 32;
  for (int r0 = 0; r0 < R; r0 += CH) {
    const int n = std::min(CH, R - r0);
    arena_.off = 0;
    bf16* h = A<bf16>((size_t)n * H);
    CUDA_CHECK(cudaMemcpy(h, hh.data() + (size_t)r0 * H, (size_t)n * H * 2, cudaMemcpyHostToDevice));
    bf16* lg = A<bf16>((size_t)n * VOCAB);
    gemm_bf16(h, n, w_.lm_head.w.as<bf16>(), VOCAB, H, lg);
    CUDA_CHECK(cudaMemcpy(out.data() + (size_t)r0 * VOCAB, lg, (size_t)n * VOCAB * 2, cudaMemcpyDeviceToHost));
  }
  return out;
}

std::vector<int64_t> Engine::argmax_logits(const std::vector<uint16_t>& hh, int R) {
  std::vector<int64_t> res(R);
  const int CH = 32;
  std::vector<uint16_t> buf;
  for (int r0 = 0; r0 < R; r0 += CH) {
    const int n = std::min(CH, R - r0);
    std::vector<uint16_t> sub(hh.begin() + (size_t)r0 * H, hh.begin() + (size_t)(r0 + n) * H);
    buf = logits(sub, n);
    for (int r = 0; r < n; ++r) {
      float best = -INFINITY;
      int bi = 0;
      for (int v = 0; v < VOCAB; ++v) {
        uint32_t u = (uint32_t)buf[(size_t)r * VOCAB + v] << 16;
        float f;
        std::memcpy(&f, &u, 4);
        if (f > best) {
          best = f;
          bi = v;
        }
      }
      res[r0 + r] = bi;
    }
  }
  return res;
}

void Engine::mtp_forward(const std::vector<int64_t>& ids, const std::vector<uint16_t>& X4h, int pos0, std::vector<uint16_t>& sample, std::vector<uint16_t>& X2) {
  if (!w_.mtp.loaded) throw std::runtime_error("MTP not loaded");
  const MtpW& mw = w_.mtp;
  const LayerW& lw = mw.layer;
  const int T = (int)ids.size();
  arena_.off = 0;
  int64_t* idd = A<int64_t>(T);
  dup(ids, idd);
  bf16* X4 = A<bf16>((size_t)T * H4);
  CUDA_CHECK(cudaMemcpy(X4, X4h.data(), X4h.size() * 2, cudaMemcpyHostToDevice));
  bf16* e0 = A<bf16>((size_t)T * H);
  gather_embed(w_.embed.as<bf16>(), idd, T, e0);
  bf16* e1 = A<bf16>((size_t)T * H);
  rms_gemma(e0, T, 1, H, H, 0, e1, H, 0, nullptr, mw.pre_norm_e.as<float>(), false, c_.eps);
  bf16* e = A<bf16>((size_t)T * H);
  gemm_bf16(e1, T, mw.fc_embedding.w.as<bf16>(), H, H, e);
  bf16* h1 = A<bf16>((size_t)T * H4);
  rms_gemma(X4, T, 1, H4, H4, 0, h1, H4, 0, nullptr, mw.pre_norm_h.as<float>(), false, c_.eps);
  bf16* h = A<bf16>((size_t)T * H4);
  gemm_bf16(h1, T * S, mw.fc_hidden.w.as<bf16>(), H, H, h);  // [T,4,H] rows share the weights
  bf16* X = A<bf16>((size_t)T * H4);
  mtp_merge(h, e, T, X);
  const std::string P = "mtp";
  HcOut a = hc_mix(lw.attn_hc, X, T, true, "mtp.attn_hc");
  bf16* out = qsa(c_.n_layers, lw, true, a.blk, T, pos0, P);
  hc_combine(X, out, a.inj, T, X);
  HcOut m = hc_mix(lw.mlp_hc, X, T, true, "mtp.mlp_hc");
  MoeOut mo = moe_dev(lw, true, m.blk, T, P);
  hc_combine_moe(X, mo.routed, mo.shared, mo.gl, m.inj, T, X, nullptr);
  bf16* smp = mixer_out(mw.final_hc, X, T, "mtp.final");
  sample.resize((size_t)T * H);
  X2.resize((size_t)T * H4);
  CUDA_CHECK(cudaMemcpy(sample.data(), smp, sample.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(X2.data(), X, X2.size() * 2, cudaMemcpyDeviceToHost));
}

void Engine::quant_probe(const std::vector<uint16_t>& xh, int R, int K, float gs, std::vector<uint8_t>& codes, std::vector<uint8_t>& sc) {
  arena_.off = 0;
  bf16* x = A<bf16>((size_t)R * K);
  CUDA_CHECK(cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
  uint8_t* c = A<uint8_t>((size_t)R * K / 2);
  uint8_t* s = A<uint8_t>((size_t)R * K / 16);
  nvfp4_quant(x, nullptr, R, K, gs, c, s);
  codes.resize((size_t)R * K / 2);
  sc.resize((size_t)R * K / 16);
  CUDA_CHECK(cudaMemcpy(codes.data(), c, codes.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(sc.data(), s, sc.size(), cudaMemcpyDeviceToHost));
}

void Engine::gdn_state(int L, std::vector<uint16_t>& conv_hist, std::vector<float>& S) {
  GdnState& g = gdn_.at(L);
  conv_hist.resize((size_t)3 * GDN_C);
  S.resize((size_t)GDN_NV * 128 * 128);
  CUDA_CHECK(cudaMemcpy(conv_hist.data(), g.hist.ptr, conv_hist.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(S.data(), g.S.ptr, S.size() * 4, cudaMemcpyDeviceToHost));
}

}  // namespace q4m
