#pragma once
// SH2: certified screening lm_head (docs/qwen4_screen_head_plan.md). An INT8 copy of the BF16 lm_head (one power-of-two scale per 32 weights) brackets every
// reference logit in [lo, hi] (bf16 values, rigorous, round-up arithmetic); only the rows that can influence the output are recomputed with today's per-row
// arithmetic, and the K2 sampler sees exact values for them and -inf elsewhere. Everything else (the BF16 head, the full GEMV) is unchanged; the full GEMV
// runs as the fallback whenever a row is not certifiable (non-finite input, candidate set above the cap, ineligible sampler parameters).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "engine_q4m/spec.hpp"

namespace q4m {

constexpr int SCR_G = 48;      // CTAs per row along the vocabulary in the selection kernels = candidate slabs per row = argmax partials written by the recompute
constexpr int SCR_CAP = 4096;  // candidate cap per row (above it the launch falls back to the full GEMV)
constexpr int SCR_NB = 4096;   // bins (1/64 logit) of the K-th largest histogram

// rows [r0, r0 + T) of one sequence. sp == nullptr: greedy (the sampler is not involved: argmax of the bf16 logits, ties to the lowest index).
struct ScrGroup {
  const SampDev* sp;
  const int32_t* counts;
  const uint32_t* pbits;
  const int32_t* vtok;  // the group's verify tokens (drafts of rows before row t count as generated)
  int r0, T;
};
struct ScrWork {
  uint32_t* lh;    // [TMAX][V] lo | hi << 16 (bf16)
  float* bmax;     // [TMAX][SCR_G]
  uint32_t* hist;  // [TMAX][SCR_NB]
  int32_t* cnt;    // [TMAX][SCR_G]
  int32_t* slab;   // [TMAX][SCR_G][SCR_CAP]
  int32_t* flag;   // [TMAX] bit 0 non-finite, 1 ineligible sampler parameters, 2 no valid entry
  int32_t* fb;     // [0] fallback (run the full GEMV), [1] ticket
  unsigned long long* stats;
};
enum {
  SCR_ST_LAUNCH,
  SCR_ST_FALLBACK,
  SCR_ST_NONFINITE,
  SCR_ST_INELIG,
  SCR_ST_CAP,
  SCR_ST_ROWS,
  SCR_ST_CAND,
  SCR_ST_CANDMAX,
  SCR_ST_VIOL,
  SCR_ST_CHECKED,
  SCR_ST_SKIPPED,  // check mode: (row, CTA) pairs skipped because the row was flagged non-finite
  SCR_ST_N
};
struct ScrArgs {
  ScrWork w;
  ScrGroup g[4];
  int ng = 0;
  int T = 1;  // rows
  const bf16* h = nullptr;
  int hstride = 2048;
  const uint8_t* w8 = nullptr;
  const uint8_t* sc8 = nullptr;
  const bf16* w16 = nullptr;
  bf16* logits = nullptr;  // row t at t * V
  int V = 0;
  float* am_val = nullptr;
  int* am_idx = nullptr;
  int am_stride = 4096;
  unsigned fillmask = 0;  // rows whose logits start as -inf (every row that goes to the sampler)
  int force = 0;          // check mode: always take the full GEMV
};
// Load time: int8 codes and ue8m0 scales of the BF16 head [V][2048]; *bad = elements with |W - q s| > s / 2, a non-finite weight or a scale outside the
// representable range (the screen is refused unless it is 0).
void scr_quantize(const bf16* w16, int V, int8_t* w8, uint8_t* sc8, unsigned long long* bad, cudaStream_t);
// The pipeline. Between scr_select and scr_recompute the caller runs the full GEMV (rgemv, EPI_ARGMAX) with active = w.fb: it does nothing (and writes -inf
// argmax partials) unless the selection decided on the fallback.
void scr_screen(const ScrArgs&, cudaStream_t);     // K-S
void scr_select(const ScrArgs&, cudaStream_t);     // K-C (three launches, the last one decides the fallback)
void scr_recompute(const ScrArgs&, cudaStream_t);  // K-R
void scr_check(const ScrArgs&, cudaStream_t);      // check mode: bound violations against the full logits
void scr_warm();                                   // occupancy queries of the screen kernels (T = 1..8) and rgemv: never first inside a stream capture

// RAII: marks the launches made inside the scope as the screened-head variant (Engine::scr_cur_; spec_run_graph adds it to the graph key)
struct ScrScope {
  bool& r;
  bool old;
  ScrScope(bool& x, bool v) : r(x), old(x) { r = v; }
  ~ScrScope() { r = old; }
};

}  // namespace q4m
