#pragma once
// S3 (docs/qwen4_dflash_plan.md section 3.3 / 3.4): sampled drafting with the DFlash2 selector walk. New file; the S2 kernels are untouched.
//   * df_walk_sample: the walk of dflash_q4m.cu with the choice drawn from q_s = the processed (temperature, min_p, top_k, top_p) softmax of the 16 realised
//     candidate scores of step s, by inverse CDF with the request's Philox stream (purpose PH_DFDRAFT, index = the position of the draft token, the index the
//     verifier's uniforms use for it). q_s is written into the token-space row s of `q` (zero elsewhere), which sample_rows (M1) takes as the drafter's
//     distribution: pacc = min(1, p / q), residual max(p - q, 0).
//   * df_sample_test: the production walk + sample_rows + accept kernels on synthetic rows (distribution gates).
#include <cstdint>

#include "engine_q4m/dflash_q4m.hpp"
#include "engine_q4m/spec.hpp"

namespace q4m {

struct DfWalkSampArgs {
  DfWalkArgs w;
  const SampDev* sp = nullptr;
  float* q = nullptr;              // [rows][qstride] token space; the caller zeroes the rows before the call
  int qstride = 0;
  const int32_t* posp = nullptr;   // device: position of row 0 (the anchor); draft s is the token at position *posp + s + 1
};
void df_walk_sample(const DfWalkSampArgs&, cudaStream_t);

// n_trials generations of G = 2 tokens through the production kernels on synthetic rows. plog [L][V] bf16 bits (L >= K + 2, row r = the target's logits for
// the position of row r of the cycle starting at 0 / 1); the walk of the cycle starting at s uses cand_tok / cand_val [L][16], g [L][256] (bf16 bits) rows s + r,
// pred / succ [V][256] (bf16 bits) and the anchor token anchors[s]. h1 [V], h2 [V][V], hc [16] as m1_test.
void df_sample_test(const uint16_t* plog, int L, int V, const int32_t* cand_tok, const float* cand_val, const uint16_t* g, const uint16_t* pred,
                    const uint16_t* succ, const int32_t* anchors, int K, int n_trials, const SampDev& sp, unsigned long long* h1, unsigned long long* h2,
                    unsigned long long* hc);

}  // namespace q4m
