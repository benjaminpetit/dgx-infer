// SH2: certified screening lm_head, engine side (docs/qwen4_screen_head_plan.md, kernels in screen_head_k.inc): the INT8 copy at load, eligibility per request,
// the launch sequence that replaces the lm_head GEMV of the four verify / decode paths, statistics and the probe test seam.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "engine_q4m/engine.hpp"
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_ctx.hpp"
#include "engine_q4m/screen_head.hpp"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/spec_ctx.hpp"

namespace q4m {

struct Engine::ScrHead {
  DeviceBuffer w8, sc8, lh, bmax, hist, cnt, slab, flag, fb, stats;
  bool check = false;
};

// The screening head is ON by default (the gates of docs/qwen4_results.md "SH2" passed); DGXI_SCREEN_HEAD=0 disables it; DGXI_SCREEN_CHECK=1 additionally runs the full GEMV every time and counts
// bound violations (lo <= ref <= hi on every logit) in the statistics: the launch outputs are then the full head's (no screening effect).
void Engine::screen_build() {
  const char* e = std::getenv("DGXI_SCREEN_HEAD");
  if (e && e[0] == '0') return;
  if (!w_.lm_head.w.ptr || w_.lm_head.fmt != WFmt::BF16) return;
  auto S = std::make_shared<ScrHead>();
  S->w8 = DeviceBuffer::alloc((size_t)VOCAB * 2048);
  S->sc8 = DeviceBuffer::alloc((size_t)VOCAB * 64);
  S->lh = DeviceBuffer::alloc((size_t)TMAX * VOCAB * 4);
  S->bmax = DeviceBuffer::alloc((size_t)TMAX * SCR_G * 4);
  S->hist = DeviceBuffer::alloc((size_t)TMAX * SCR_NB * 4);
  S->cnt = DeviceBuffer::alloc((size_t)TMAX * SCR_G * 4);
  S->slab = DeviceBuffer::alloc((size_t)TMAX * SCR_G * SCR_CAP * 4);
  S->flag = DeviceBuffer::alloc(256);
  S->fb = DeviceBuffer::alloc(256);
  S->stats = DeviceBuffer::alloc(8 * 32);
  CUDA_CHECK(cudaMemset(S->flag.ptr, 0, S->flag.bytes));
  CUDA_CHECK(cudaMemset(S->fb.ptr, 0, S->fb.bytes));
  CUDA_CHECK(cudaMemset(S->stats.ptr, 0, S->stats.bytes));
  CUDA_CHECK(cudaMemset(S->cnt.ptr, 0, S->cnt.bytes));
  unsigned long long* bad = S->stats.as<unsigned long long>() + 31;  // scratch counter outside the statistics
  scr_quantize(w_.lm_head.w.as<bf16>(), VOCAB, S->w8.as<int8_t>(), S->sc8.as<uint8_t>(), bad, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  unsigned long long nb = 0;
  CUDA_CHECK(cudaMemcpy(&nb, bad, 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemset(bad, 0, 8));
  if (nb) {
    std::fprintf(stderr, "[screen-head] REFUSED: %llu elements fail the quantisation check (|W - q s| <= s / 2, finite, scale in range)\n", nb);
    return;
  }
  const char* c = std::getenv("DGXI_SCREEN_CHECK");
  S->check = c && c[0] == '1';
  scr_warm();  // occupancy queries outside any stream capture
  scr_ = S;
  scr_ready_ = true;
  std::fprintf(stderr, "[screen-head] INT8 screening copy ready (%.1f MB), check mode %d\n", (double)(S->w8.bytes + S->sc8.bytes) / 1048576.0, (int)S->check);
}

// A request is screened when its sampler parameters are covered by the certified policies (plan section 3): greedy (with or without penalties), top_k > 0
// (K < V), or min_p > 0. top_p alone, untruncated sampling and logprobs requests keep the BF16 head. The kernels re-check the parameters on the device and fall
// back to the full GEMV for a row that is not covered, so a mismatch here costs speed only.
bool Engine::scr_ok(const SpecOpts& o, bool sampling) const {
  if (!scr_ready_) return false;
  if (!sampling) return true;
  const SamplingParams& sp = o.sp;
  if (sp.temperature == 0.f) return true;  // greedy with penalties
  return (sp.top_k > 0 && sp.top_k < VOCAB) || sp.min_p > 0.f;
}

int Engine::scr_lm_head(const RGemvParams& g, cudaStream_t s, const ScrGroup* grp, int ng, unsigned fillmask) {
  ScrHead& H = *scr_;
  ScrArgs a{};
  a.w.lh = H.lh.as<uint32_t>();
  a.w.bmax = H.bmax.as<float>();
  a.w.hist = H.hist.as<uint32_t>();
  a.w.cnt = H.cnt.as<int32_t>();
  a.w.slab = H.slab.as<int32_t>();
  a.w.flag = H.flag.as<int32_t>();
  a.w.fb = H.fb.as<int32_t>();
  a.w.stats = H.stats.as<unsigned long long>();
  a.ng = ng;
  for (int i = 0; i < ng; ++i) a.g[i] = grp[i];
  a.T = g.T;
  a.h = g.x;
  a.hstride = g.xstride;
  a.w8 = H.w8.as<uint8_t>();
  a.sc8 = H.sc8.as<uint8_t>();
  a.w16 = reinterpret_cast<const bf16*>(g.seg[0].w);
  a.logits = g.seg[0].y;
  a.V = VOCAB;
  a.am_val = g.am_val;
  a.am_idx = g.am_idx;
  a.am_stride = g.am_stride;
  a.fillmask = fillmask;
  a.force = H.check ? 1 : 0;
  scr_screen(a, s);
  scr_select(a, s);
  RGemvParams ff = g;  // K-F: today's full GEMV, a no-op (it only clears the argmax partials) unless the selection set the fallback flag
  ff.active = H.fb.as<int32_t>();
  const int nblk = rgemv(ff, s);
  if (nblk < SCR_G) throw std::runtime_error("screen head: the full GEMV has fewer argmax partials than the recompute writes");
  scr_recompute(a, s);
  if (H.check) scr_check(a, s);
  return nblk;
}

// solo verify (MTP / DFlash): one group, the bound slot's sampler state
int Engine::scr_verify(const RGemvParams& g, cudaStream_t s, int T) {
  SpecCtx& S = *spec_;
  ScrGroup gr{S.sampling ? S.samp : nullptr, S.counts, S.pbits, S.vtok, 0, T};
  return scr_lm_head(g, s, &gr, 1, S.sampling ? ((1u << T) - 1u) : 0u);
}

// batched verify: one group per sequence
int Engine::scr_verify_b(const RGemvParams& g, cudaStream_t s) {
  SpecCtx& S = *spec_;
  const BPlan& P = bplan_;
  ScrGroup gr[4];
  unsigned mask = 0;
  for (int i = 0; i < P.n; ++i) {
    const int sl = P.slot[i], r0 = P.row0[i], T = P.T[i];
    gr[i] = ScrGroup{P.samp[i] ? S.sampB + sl : nullptr, S.countsB + (size_t)sl * VOCAB, S.pbitsB + (size_t)sl * (VOCAB / 32 + 2), S.vtok + r0, r0, T};
    if (P.samp[i])
      for (int t = 0; t < T; ++t) mask |= 1u << (r0 + t);
  }
  return scr_lm_head(g, s, gr, P.n, mask);
}

// T = 1 decode step (greedy, argmax only)
int Engine::scr_step_t1(cudaStream_t s) {
  FastCtx& f = *fast_;
  RGemvParams g{};
  g.T = 1;
  g.K = 2048;
  g.x = f.bi;
  g.xstride = H;
  g.nseg = 1;
  g.seg[0] = rseg(w_.lm_head, EPI_ARGMAX, f.logits, VOCAB);
  rfinish(g);
  g.am_val = f.am_val;
  g.am_idx = f.am_idx;
  g.am_stride = 4096;
  ScrGroup gr{nullptr, nullptr, nullptr, nullptr, 0, 1};
  return scr_lm_head(g, s, &gr, 1, 0u);
}

void Engine::screen_report() {
  if (!scr_) return;
  const auto st = screen_stats(false);
  if (st.at("scr_launches") == 0) return;
  std::fprintf(stderr, "[screen-head] stats:");
  for (const auto& kv : st) std::fprintf(stderr, " %s=%.0f", kv.first.c_str(), kv.second);
  std::fprintf(stderr, "\n");
}

std::map<std::string, double> Engine::screen_stats(bool reset) {
  std::map<std::string, double> r;
  if (!scr_) return r;
  if (fast_) CUDA_CHECK(cudaStreamSynchronize(fast_->s));  // the engine stream is non-blocking: the counters are read after its work
  unsigned long long v[SCR_ST_N];
  CUDA_CHECK(cudaMemcpy(v, scr_->stats.ptr, sizeof v, cudaMemcpyDeviceToHost));
  static const char* names[SCR_ST_N] = {"launches", "fallbacks", "nonfinite_rows", "ineligible_rows", "cap_rows", "rows", "cand_total", "cand_max", "violations", "checked", "skipped_flagged"};
  for (int i = 0; i < SCR_ST_N; ++i) r[std::string("scr_") + names[i]] = (double)v[i];
  if (reset) CUDA_CHECK(cudaMemset(scr_->stats.ptr, 0, sizeof v));
  return r;
}

// Test seam: the screen pipeline on supplied hidden rows h [R][2048] bf16 (a solo verify of R rows), next to the full GEMV. Outputs: the full and the screened
// logits rows and the argmax tokens of both; the fallback flag and the candidate counts. The caller compares the K2 sampler's output on both logit sets
// (sampler_test) for the sampled policies.
void Engine::screen_probe(const uint16_t* h, int R, bool sampled, const SamplingParams& sp, const int32_t* counts, const uint32_t* pbits, const int32_t* vtok,
                          std::vector<uint16_t>& lfull, std::vector<uint16_t>& lscr, std::vector<int32_t>& tfull, std::vector<int32_t>& tscr, int& fb,
                          std::vector<int32_t>& ncand) {
  if (!scr_) throw std::runtime_error("screen_probe: the screening head is not enabled (refused at load, or DGXI_SCREEN_HEAD=0)");
  spec_alloc();
  if (R < 1 || R > TMAX) throw std::runtime_error("screen_probe: 1..16 rows");
  if (sampled && R > 8) throw std::runtime_error("screen_probe: a sampled group takes at most 8 rows");  // review 4 (H6): the policy kernels keep 8 draft tokens
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  cudaStream_t s = f.s;
  CUDA_CHECK(cudaStreamSynchronize(s));
  DeviceBuffer hb = DeviceBuffer::alloc((size_t)R * H * 2), lf = DeviceBuffer::alloc((size_t)R * VOCAB * 2), ls = DeviceBuffer::alloc((size_t)R * VOCAB * 2);
  CUDA_CHECK(cudaMemcpy(hb.ptr, h, (size_t)R * H * 2, cudaMemcpyHostToDevice));
  if (sampled) {
    SampDev d{};
    d.temperature = sp.temperature;
    d.top_p = sp.top_p;
    d.min_p = sp.min_p;
    d.rep = sp.repetition_penalty;
    d.pres = sp.presence_penalty;
    d.freq = sp.frequency_penalty;
    d.top_k = sp.top_k;
    d.v_valid = vocab_valid_;
    d.flags = sp.temperature == 0.f ? SAMP_F_GREEDY_PEN : 0;
    d.seed = sp.seed;
    CUDA_CHECK(cudaMemcpy(S.samp, &d, sizeof d, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(S.counts, counts, (size_t)VOCAB * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(S.pbits, pbits, ((size_t)VOCAB / 32 + 2) * 4, cudaMemcpyHostToDevice));
  }
  int32_t vt[TMAX] = {};  // review 4 (H6): TMAX rows (the buffer was 8 and R goes to 16)
  for (int i = 0; i < R; ++i) vt[i] = vtok[i];
  CUDA_CHECK(cudaMemcpy(S.vtok, vt, sizeof vt, cudaMemcpyHostToDevice));
  auto mk = [&](bf16* y) {
    RGemvParams g{};
    g.T = R;
    g.K = 2048;
    g.x = reinterpret_cast<const bf16*>(hb.ptr);
    g.xstride = H;
    g.nseg = 1;
    g.seg[0] = rseg(w_.lm_head, EPI_ARGMAX, y, VOCAB);
    rfinish(g);
    g.am_val = S.am_val;
    g.am_idx = S.am_idx;
    g.am_stride = AMS;
    return g;
  };
  tfull.assign(TMAX, 0);
  tscr.assign(TMAX, 0);
  {  // the full head
    RGemvParams g = mk(lf.as<bf16>());
    const int nblk = rgemv(g, s);
    argmax_rows(S.am_val, S.am_idx, nblk, AMS, R, S.am_tok, s);
    CUDA_CHECK(cudaMemcpyAsync(tfull.data(), S.am_tok, (size_t)R * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  CUDA_CHECK(cudaMemset(S.am_val, 0, (size_t)TMAX * AMS * 4));
  {  // the screened head
    RGemvParams g = mk(ls.as<bf16>());
    ScrGroup gr{sampled ? S.samp : nullptr, S.counts, S.pbits, S.vtok, 0, R};
    const int nblk = scr_lm_head(g, s, &gr, 1, sampled ? ((1u << R) - 1u) : 0u);
    argmax_rows(S.am_val, S.am_idx, nblk, AMS, R, S.am_tok, s);
    CUDA_CHECK(cudaMemcpyAsync(tscr.data(), S.am_tok, (size_t)R * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  int32_t fbh = 0;
  std::vector<int32_t> cn((size_t)TMAX * SCR_G);
  CUDA_CHECK(cudaMemcpy(&fbh, scr_->fb.ptr, 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(cn.data(), scr_->cnt.ptr, cn.size() * 4, cudaMemcpyDeviceToHost));
  fb = fbh;
  ncand.assign(R, 0);
  for (int t = 0; t < R; ++t)
    for (int b = 0; b < SCR_G; ++b) ncand[t] += cn[(size_t)t * SCR_G + b];
  lfull.resize((size_t)R * VOCAB);
  lscr.resize((size_t)R * VOCAB);
  CUDA_CHECK(cudaMemcpy(lfull.data(), lf.ptr, lfull.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(lscr.data(), ls.ptr, lscr.size() * 2, cudaMemcpyDeviceToHost));
}

// Timing seam: the lm_head launch sequence (full GEMV + argmax_rows vs the screened pipeline + argmax_rows) of R rows h [R][2048] in CUDA graphs, `reps`
// replays each; microseconds per launch sequence. Greedy rows; the screened sequence's fallback flag is reported (must be 0 for the number to mean anything).
std::map<std::string, double> Engine::screen_bench(const uint16_t* h, int R, int reps) {
  if (!scr_) throw std::runtime_error("screen_bench: the screening head is not enabled (refused at load, or DGXI_SCREEN_HEAD=0)");
  spec_alloc();
  if (R < 1 || R > TMAX) throw std::runtime_error("screen_bench: 1..16 rows");
  SpecCtx& S = *spec_;
  FastCtx& f = *fast_;
  cudaStream_t s = f.s;
  CUDA_CHECK(cudaStreamSynchronize(s));
  DeviceBuffer hb = DeviceBuffer::alloc((size_t)R * H * 2);
  CUDA_CHECK(cudaMemcpy(hb.ptr, h, (size_t)R * H * 2, cudaMemcpyHostToDevice));
  auto mk = [&]() {
    RGemvParams g{};
    g.T = R;
    g.K = 2048;
    g.x = reinterpret_cast<const bf16*>(hb.ptr);
    g.xstride = H;
    g.nseg = 1;
    g.seg[0] = rseg(w_.lm_head, EPI_ARGMAX, S.logits, VOCAB);
    rfinish(g);
    g.am_val = S.am_val;
    g.am_idx = S.am_idx;
    g.am_stride = AMS;
    return g;
  };
  std::map<std::string, double> r;
  for (int scr = 0; scr < 2; ++scr) {
    cudaGraph_t g;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    try {
      RGemvParams p = mk();
      ScrGroup gr{nullptr, nullptr, nullptr, nullptr, 0, R};
      const int nblk = scr ? scr_lm_head(p, s, &gr, 1, 0u) : rgemv(p, s);
      argmax_rows(S.am_val, S.am_idx, nblk, AMS, R, S.am_tok, s);
    } catch (...) {
      cudaStreamEndCapture(s, &g);
      throw;
    }
    CUDA_CHECK(cudaStreamEndCapture(s, &g));
    cudaGraphExec_t e;
    CUDA_CHECK(cudaGraphInstantiate(&e, g, 0));
    cudaGraphDestroy(g);
    for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(e, s));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, s);
    for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaGraphLaunch(e, s));
    cudaEventRecord(b, s);
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    r[scr ? "scr_us" : "full_us"] = (double)ms * 1000.0 / reps;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(e);
  }
  int32_t fbh = 0;
  CUDA_CHECK(cudaMemcpy(&fbh, scr_->fb.ptr, 4, cudaMemcpyDeviceToHost));
  r["fallback"] = fbh;
  return r;
}

}  // namespace q4m
