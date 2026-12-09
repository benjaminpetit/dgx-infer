// QS: one-pass QSA select for the T verify rows of ONE sequence (docs/qwen4_results.md "QS: one-pass QSA select"; study docs/ferrite_study.md idea 3).
// The compressed indexer keys of a layer are read ONCE for all T rows in a fixed-grid pass (graph capturable: the grid does not depend on the position; the
// CTAs stride over the blocks and the device position bounds the work); the fp32 scores go to a global workspace [T][ld] and the existing exact long
// select (pf_qsa_select_dec_rows = long_select_kernel, one CTA per row) picks the top-512 blocks.
// Exactness: the score of (row, block) is the SAME arithmetic as qsa_select_kernel / dec_score_kernel / the prefill tiles: per indexer head one sequential
// fmaf chain over d = 0..127 starting from 0, relu, head sum from 0 in head order (fp32). Only the (row, head, block) work is regrouped (T rows share one key
// load), never the order of an accumulation, so every score is bitwise the existing one; the select kernel is the one already proven equal to the on-chip
// select (same set, ascending block order, ties to the lowest block id, dense up to 512 blocks). Rows with <= 512 blocks (dense) are written by this
// kernel's CTAs (same rule as qsa_select_kernel); the select kernel returns for them.
#include <atomic>
#include <cstdlib>
#include <stdexcept>

#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/pf_q4m_ops.hpp"

namespace q4m {
namespace {
constexpr int QS_THREADS = 128;
constexpr int QS_GRID = 96;
constexpr int QS_SEL_MAX = 2051;

template <int T>
__global__ void __launch_bounds__(QS_THREADS) qs_score_kernel(const QsOnePass a) {
  __shared__ __align__(16) float qs[IDX_D * T * 4];  // [d][row * 4 + head]
  const int tid = threadIdx.x;
  pdl_wait();
  int nbr[T];
#pragma unroll
  for (int t = 0; t < T; ++t) nbr[t] = (min(a.ctl[0].pos + t, a.max_seq - 1) + 1) / 4;  // same row positions as the select kernel (RowPos: *pos_dev + r)
  // dense rows (every key, no scores): the rule of qsa_select_kernel
  for (int t = blockIdx.x; t < T; t += gridDim.x) {
    if (nbr[t] > IDX_BUDGET_BLOCKS) continue;
    const int p = min(a.ctl[0].pos + t, a.max_seq - 1);
    int32_t* row = a.sel + (size_t)t * 2052;
    for (int i = tid; i < QS_SEL_MAX; i += QS_THREADS) row[i] = i < p + 1 ? i : -1;
    if (tid == 0) row[QS_SEL_MAX] = p + 1;
  }
  const int nbmax = nbr[T - 1] > nbr[0] ? nbr[T - 1] : nbr[0];
  if (nbmax <= IDX_BUDGET_BLOCKS) return;
  for (int i = tid; i < T * 512; i += QS_THREADS) {
    const int t = i >> 9, hd = i & 511, h = hd >> 7, d = hd & 127;
    qs[d * (T * 4) + t * 4 + h] = ldbf(a.iqq + (size_t)t * 512 + hd);
  }
  __syncthreads();
  for (int b = blockIdx.x * QS_THREADS + tid; b < nbmax; b += gridDim.x * QS_THREADS) {
    const uint4* row = reinterpret_cast<const uint4*>(a.ck + (size_t)b * 128);
    float acc[T][4];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int h = 0; h < 4; ++h) acc[t][h] = 0.f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      uint4 w[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) w[c] = ldg16(row + half * 8 + c);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const uint32_t u[4] = {w[c].x, w[c].y, w[c].z, w[c].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float k0 = __uint_as_float(u[e] << 16), k1 = __uint_as_float(u[e] & 0xffff0000u);
          const int dd = (half * 8 + c) * 8 + 2 * e;
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const float4 q0 = *reinterpret_cast<const float4*>(&qs[dd * (T * 4) + t * 4]);
            acc[t][0] = fmaf(q0.x, k0, acc[t][0]);
            acc[t][1] = fmaf(q0.y, k0, acc[t][1]);
            acc[t][2] = fmaf(q0.z, k0, acc[t][2]);
            acc[t][3] = fmaf(q0.w, k0, acc[t][3]);
          }
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const float4 q1 = *reinterpret_cast<const float4*>(&qs[(dd + 1) * (T * 4) + t * 4]);
            acc[t][0] = fmaf(q1.x, k1, acc[t][0]);
            acc[t][1] = fmaf(q1.y, k1, acc[t][1]);
            acc[t][2] = fmaf(q1.z, k1, acc[t][2]);
            acc[t][3] = fmaf(q1.w, k1, acc[t][3]);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (b < nbr[t]) {
        float s = 0.f;
        s = __fadd_rn(s, fmaxf(acc[t][0], 0.f));
        s = __fadd_rn(s, fmaxf(acc[t][1], 0.f));
        s = __fadd_rn(s, fmaxf(acc[t][2], 0.f));
        s = __fadd_rn(s, fmaxf(acc[t][3], 0.f));
        a.ws[(size_t)t * a.ld + b] = s;
      }
    }
  }
}

std::atomic<bool> g_onepass{[] {
  const char* e = std::getenv("DGXI_QSA_ONEPASS");
  return e && e[0] == '1';
}()};
}  // namespace

bool qsa_onepass_on() { return g_onepass.load(std::memory_order_relaxed); }
void qsa_onepass_set(bool on) { g_onepass.store(on, std::memory_order_relaxed); }

void qsa_select_onepass(const QsOnePass& a, cudaStream_t s) {
  if (a.T < 1 || a.T > 8) throw std::runtime_error("qsa_select_onepass: 1..8 rows");
  if (!a.ws || a.ld < a.max_seq / 4 + 1 || (a.ld & 3) || (reinterpret_cast<uintptr_t>(a.ws) & 15)) throw std::runtime_error("qsa_select_onepass: bad score workspace");
  switch (a.T) {
#define QS_CASE(N) \
  case N: launch_pdl(qs_score_kernel<N>, dim3(QS_GRID), dim3(QS_THREADS), 0, s, a); break;
    QS_CASE(1) QS_CASE(2) QS_CASE(3) QS_CASE(4) QS_CASE(5) QS_CASE(6) QS_CASE(7) QS_CASE(8)
#undef QS_CASE
  }
  // workspace layout: scores [8][ld] then the select kernel's int counter
  pf_qsa_select_dec_rows(a.ws, a.ld, &a.ctl[0].pos, a.T, a.max_seq, a.sel, reinterpret_cast<int*>(a.ws + (size_t)8 * a.ld), s);
}
size_t qsa_onepass_ws_floats(int max_seq) { return (size_t)8 * pf_dec_ws_ld(max_seq) + 64; }
}  // namespace q4m
