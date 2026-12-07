#pragma once
// A2 / A3 (docs/qwen4_adaptive_plan.md section 3 / 7.1): the verify-width policies of the DFlash2 cycle. df_policy_n (greedy) is host code (std::exp in double); df_policy_n_conf (sampled, A3) is __host__ __device__.
// P1: n = max{ s <= kq : P_s >= tau }, n >= 1, P_s = prod_{j <= s} (max softmax of the 16 realised walk scores of draft row j); the verify width is T = n + 1.
// Greedy (A2): every T keeps the output bitwise equal to non-speculative decode (the target verifies each row). The prefix product is non increasing, so the first failure ends the scan.
#include <algorithm>
#include <cmath>

#if defined(__CUDACC__)
#define DF_POLICY_HD __host__ __device__
#else
#define DF_POLICY_HD
#endif

namespace q4m {

constexpr int DF_POLICY_KS = 16;  // candidate scores per draft row (DF_KSEL)

// scores [kq][16] f32 (D.scores after the query pass); returns n in [1, kq]
inline int df_policy_n(const float* scores, int kq, float tau) {
  double P = 1.0;
  int n = 1;
  for (int s = 0; s < kq; ++s) {
    const float* r = scores + (size_t)s * DF_POLICY_KS;
    float mx = r[0];
    for (int i = 1; i < DF_POLICY_KS; ++i) mx = std::max(mx, r[i]);
    double sum = 0.0;
    for (int i = 0; i < DF_POLICY_KS; ++i) sum += std::exp((double)(r[i] - mx));
    P *= 1.0 / sum;
    if (P < (double)tau) break;
    n = s + 1;
  }
  return n;
}


// A3 (sampled requests): the same threshold rule on the prefix product of the walk's own confidences, conf[s] = max q_s = 1 / Z of the processed distribution of
// row s, written by df_walk_samp_kernel BEFORE it draws d_s (it is a function of the context and d_1 .. d_{s-1} only: condition C1 of plan section 4.3; it never
// contains q_s(d_s), d_s or a later draft). max q = 1 / Z assumes distinct candidate ids (exactness does not depend on it). The host (engine) and the device (the synthetic seam) call this one function, so there is a single rule.
// n = max{ s <= kq : prod_{j <= s} conf[j] >= tau }, n >= 1 (the first row is always verified); the verify width is T = n + 1. The product is non increasing.
DF_POLICY_HD inline int df_policy_n_conf(const float* conf, int kq, float tau) {
  double P = 1.0;
  int n = 1;
  for (int s = 0; s < kq; ++s) {
    P *= (double)conf[s];
    if (P < (double)tau) break;
    n = s + 1;
  }
  return n;
}

}  // namespace q4m
