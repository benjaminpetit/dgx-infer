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

// The width rule of the synthetic seam (A3). FIXED: today's fixed width K (the S3 gates). P1: the production rule, df_policy_n_conf on the walk's conf = max q_s
// (drawn before d_s; condition C1 of docs/qwen4_adaptive_plan.md 4.3). The NEG_* rules are NEGATIVE CONTROLS that violate a condition on purpose; the
// distribution test must FAIL them (proof that it has power). They exist only in this seam, never in an engine path.
enum DfRule : int {
  DF_RULE_FIXED = 0,
  DF_RULE_P1 = 1,
  DF_RULE_NEG_QD = 2,     // C1 violated: verify d_j iff q_j(d_j) >= cpar (cut at the first row where it fails; row 1 always verified)
  DF_RULE_NEG_HYST = 3,   // C2 violated: the second cycle's width is capped by max(1, n_first - 2) (hysteresis on the width)
  DF_RULE_NEG_LATER = 4   // C1 violated: P1, then drop the last row n (n < K) when row n + 1's max q (a function of d_n) is below cpar
};

// n_trials generations of G = 2 tokens through the production kernels on synthetic rows. plog [L][V] bf16 bits (L >= K + 2, row r = the target's logits for
// the position of row r of the cycle starting at 0 / 1); the walk of the cycle starting at s uses cand_tok / cand_val [L][16], g [L][256] (bf16 bits) rows s + r,
// pred / succ [V][256] (bf16 bits) and the anchor token anchors[s]. h1 [V], h2 [V][V], hc [16] as m1_test.
// A3: rule / tau / cpar select the verify width (see DfRule; the verify of each width runs on a copy of the cycle state and the rule picks one); h3 [V] = histogram of the
// third token over the trials whose first cycle rejected row 1 and whose second cycle accepted row 1 (this statistic sees the width of the second cycle); hn [16] =
// histogram of the first cycle's chosen width n.
void df_sample_test(const uint16_t* plog, int L, int V, const int32_t* cand_tok, const float* cand_val, const uint16_t* g, const uint16_t* pred,
                    const uint16_t* succ, const int32_t* anchors, int K, int n_trials, const SampDev& sp, int rule, float tau, float cpar, unsigned long long* h1,
                    unsigned long long* h2, unsigned long long* hc, unsigned long long* h3, unsigned long long* hn);

}  // namespace q4m
