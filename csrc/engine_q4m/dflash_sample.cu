// S3: sampled DFlash2 drafting (see dflash_sample.hpp). Standard per-token rejection (Leviathan) with q = the walk's sampled distribution; the verifier is the
// existing sample_rows / spec_accept_samp pair of M1 (no kernel of it is edited).
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "engine_q4m/dflash_policy.hpp"
#include "engine_q4m/dflash_sample.hpp"
#include "engine_q4m/fast_common.cuh"
#include "loader/common.hpp"

namespace q4m {
namespace {
constexpr uint32_t PH_DFDRAFT = 4;  // spec_sample.cu uses 0 accept, 1 residual, 2 bonus, 3 MTP draft

// the same Philox4x32-10 as spec_sample.cu (own copy: that one is private to its file)
__device__ __forceinline__ float df_philox_u(uint64_t seed, uint32_t idx, uint32_t purpose) {
  uint32_t c0 = idx, c1 = purpose, c2 = 0u, c3 = 0x5eed1234u;
  uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
    const uint32_t hi1 = __umulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

// one block of 512 threads (16 warps), the score of the walk step as in df_walk_kernel, then thread 0 forms q_s and draws
__global__ void __launch_bounds__(512) df_walk_samp_kernel(const DfWalkSampArgs A) {
  const DfWalkArgs& a = A.w;
  __shared__ float pg[DF_RANK];
  __shared__ float sc[DF_KSEL];
  __shared__ int chosen;
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const SampDev sp = *A.sp;
  const int pos0 = *A.posp;
  int prev = *a.anchor_ptr;
  prev = max(0, min(prev, VOCAB - 1));
  for (int s = 0; s < a.rows; ++s) {
    if (tid < DF_RANK) pg[tid] = b2f_(a.pred[(size_t)prev * DF_RANK + tid]) * b2f_(a.g[(size_t)s * DF_RANK + tid]);
    __syncthreads();
    {
      const int cand = a.cand_tok[s * DF_KSEL + warp];
      const uint4 w = *reinterpret_cast<const uint4*>(a.succ + (size_t)cand * DF_RANK + lane * 8);
      float wf[8];
      bf16x8_to_f32(w, wf);
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) dot = fmaf(pg[lane * 8 + j], wf[j], dot);
      dot = warp_sum(dot);
      if (lane == 0) sc[warp] = a.cand_val[s * DF_KSEL + warp] + dot;
    }
    __syncthreads();
    if (tid == 0) {
      float x[DF_KSEL], e[DF_KSEL];
      float mx = -INFINITY;
      for (int i = 0; i < DF_KSEL; ++i) {
        a.scores[s * DF_KSEL + i] = sc[i];
        const int id = a.cand_tok[s * DF_KSEL + i];
        x[i] = id >= sp.v_valid ? -INFINITY : sc[i] / sp.temperature;
        mx = fmaxf(mx, x[i]);
      }
      int pick = 0;
      float cmax = 0.f;  // A3: max q_s = 1 / Z, taken from q_s BEFORE the draw (C1: no d_s, no q_s(d_s)); 0 when every candidate is masked
      float* qrow = A.q + (size_t)s * A.qstride;
      if (mx > -INFINITY) {
        if (sp.min_p > 0.f)
          for (int i = 0; i < DF_KSEL; ++i)
            if (expf(x[i] - mx) < sp.min_p) x[i] = -INFINITY;
        // order of the entries: value descending, index ascending on ties
        float xr[DF_KSEL];
        for (int i = 0; i < DF_KSEL; ++i) xr[i] = x[i];
        if (sp.top_k > 0 && sp.top_k < DF_KSEL) {
          for (int i = 0; i < DF_KSEL; ++i) {
            int rank = 0;
            for (int j = 0; j < DF_KSEL; ++j) rank += (xr[j] > xr[i] || (xr[j] == xr[i] && j < i)) ? 1 : 0;
            if (rank >= sp.top_k) x[i] = -INFINITY;
          }
          for (int i = 0; i < DF_KSEL; ++i) xr[i] = x[i];
        }
        if (sp.top_p < 1.0f) {
          float Zp = 0.f;
          for (int i = 0; i < DF_KSEL; ++i) Zp += (xr[i] > -INFINITY) ? expf(xr[i] - mx) : 0.f;
          for (int i = 0; i < DF_KSEL; ++i) {
            if (!(xr[i] > -INFINITY)) continue;
            float above = 0.f;  // mass strictly ahead of i in the order
            for (int j = 0; j < DF_KSEL; ++j)
              if (xr[j] > xr[i] || (xr[j] == xr[i] && j < i)) above += expf(xr[j] - mx);
            if (above >= sp.top_p * Zp) x[i] = -INFINITY;  // keep the smallest prefix whose mass reaches top_p
          }
        }
        float Z = 0.f;
        for (int i = 0; i < DF_KSEL; ++i) {
          e[i] = x[i] > -INFINITY ? expf(x[i] - mx) : 0.f;
          Z += e[i];
        }
        cmax = Z > 0.f ? 1.0f / Z : 0.f;  // the largest e is exp(0) = 1 (the maximum survives min_p / top_k / top_p), so max q = 1 / Z (assumes distinct candidate ids; exactness does not depend on it, only the feature value)
        const float target = df_philox_u(sp.seed, (uint32_t)(pos0 + s + 1), PH_DFDRAFT) * Z;
        float acc = 0.f;
        int last = -1;
        pick = -1;
        for (int i = 0; i < DF_KSEL; ++i)
          if (e[i] > 0.f) {
            last = i;
            acc += e[i];
            if (acc > target) {
              pick = i;
              break;
            }
          }
        if (pick < 0) pick = last;
        if (pick < 0) pick = 0;
        for (int i = 0; i < DF_KSEL; ++i)
          if (e[i] > 0.f) qrow[a.cand_tok[s * DF_KSEL + i]] += e[i] / Z;  // += (S3 review): stays exact even if candidates ever repeat (row pre-zeroed)
      }  // else: every candidate masked: a defined draft with q = 0 (always rejected, the verifier samples from p: exact)
      chosen = pick;
      a.idx[s] = pick;
      a.draft[s] = a.cand_tok[s * DF_KSEL + pick];
      a.conf[s] = cmax;  // A3: the width policy's feature (dflash_policy.hpp df_policy_n_conf); no other reader of DFlash's conf (conf_tau is 0)
    }
    __syncthreads();
    prev = a.cand_tok[s * DF_KSEL + chosen];
    __syncthreads();
  }
  if (tid == 0) *a.n_prod = a.rows;
}
}  // namespace

void df_walk_sample(const DfWalkSampArgs& a, cudaStream_t s) { launch_pdl(df_walk_samp_kernel, dim3(1), dim3(512), 0, s, a); }

// ------------------------------------------------------------------------------------------------------------------ seam
namespace {
struct DfTrial {
  int V, K, L;
  const bf16* plog;
  const int32_t* cand_tok;
  const float* cand_val;
  const bf16 *g, *pred, *succ;
  const int32_t* anchors;
  const SampDev* sp;
  SpecDev* sdev;
  int32_t *vtok, *am_tok;
  float *scr, *q, *pacc, *wscores;
  int32_t *res, *full, *widx;
  const int32_t* counts;
  const uint32_t* pbits;
  unsigned long long *h1, *h2, *hc, *ctr;
  int32_t* rec;
  // A3: adaptive verify width. The verify of every width n = nmin .. K (T = n + 1) runs on a copy of the walk's SpecDev (same q rows, same drafts, same Philox
  // positions); the width rule then picks the variant that the rule's n selects. That is exactly the cycle the engine would run with that n (the verifier's
  // uniforms are keyed by position, not by T), and no production kernel is edited or given a device-side width.
  int rule, nmin;
  float tau, cpar;
  SpecDev* wdev;
  int32_t* recv;  // [variant][which][10]
  int32_t* nsel;  // [2] the width chosen per cycle (read by the hysteresis control only)
  unsigned long long *h3, *hn;
};
__global__ void dft_begin_kernel(SpecDev* s, const unsigned long long* ctr, int which) {
  if (threadIdx.x != 0) return;
  s->pos = (int)(ctr[0] * 16ull) + which;
  s->act = 1;
  s->n_prod = 0;
  s->gen = 1;
  s->max_new = 1 << 30;
  s->n_stop = 0;
  s->force_c = 0;
}
__global__ void dft_vtok_kernel(const SpecDev* s, int32_t* vtok, int K) {
  if (threadIdx.x != 0) return;
  vtok[0] = 0;
  for (int r = 0; r < K; ++r) vtok[r + 1] = s->draft[r];
}
__global__ void dft_collect_kernel(const SpecDev* s, const int32_t* tok_out, int32_t* rec, int slot) {
  if (threadIdx.x != 0) return;
  rec[slot * 10] = s->n_acc;
  for (int i = 0; i < 9; ++i) rec[slot * 10 + 1 + i] = tok_out[i];
}
// The width rule (DfRule in dflash_sample.hpp). P1 is the production function; the others are negative controls that violate a condition of plan 4.3 on purpose.
__global__ void dft_select_kernel(const SpecDev* s, const float* q, int V, int K, int rule, float tau, float cpar, int nmin, int which, int32_t* nsel,
                                  const int32_t* recv, int32_t* rec, unsigned long long* hn) {
  if (threadIdx.x != 0) return;
  int n = K;
  if (rule == DF_RULE_P1 || rule == DF_RULE_NEG_HYST || rule == DF_RULE_NEG_LATER) n = df_policy_n_conf(s->conf, K, tau);
  if (rule == DF_RULE_NEG_QD) {
    n = K;
    for (int j = 1; j <= K; ++j) {
      if (q[(size_t)(j - 1) * V + s->draft[j - 1]] < cpar) {  // uses q_j(d_j): C1 violated
        n = j - 1;
        break;
      }
    }
    n = max(1, n);
  }
  if (rule == DF_RULE_NEG_HYST && which == 1) n = min(n, max(1, nsel[0] - 2));  // C2 violated: carries the previous width (which saw d_{<= n1}, sharing uniforms with this cycle's drafts)
  if (rule == DF_RULE_NEG_LATER && n >= 2 && n < K && s->conf[n] < cpar) n -= 1;  // conf[n] = max q of row n + 1 = a function of d_n: C1 violated
  nsel[which] = n;
  const int v = n - nmin;
  for (int i = 0; i < 10; ++i) rec[which * 10 + i] = recv[(v * 2 + which) * 10 + i];
  if (which == 0) atomicAdd(&hn[n], 1ull);
}
__global__ void dft_final_kernel(const int32_t* rec, int V, unsigned long long* h1, unsigned long long* h2, unsigned long long* hc, unsigned long long* h3,
                                 unsigned long long* ctr) {
  if (threadIdx.x != 0) return;
  const int t0 = rec[1];
  const int t1 = rec[0] >= 1 ? rec[2] : rec[11];  // the second token: from the first cycle when it accepted a draft, else the first token of the cycle at s = 1
  atomicAdd(&h1[t0], 1ull);
  atomicAdd(&h2[(size_t)t0 * V + t1], 1ull);
  atomicAdd(&hc[rec[0]], 1ull);
  if (rec[0] == 0 && rec[10] >= 1) atomicAdd(&h3[rec[12]], 1ull);  // A3: the third token, when cycle 1 rejected row 1 and cycle 2 (which starts after it) accepted its row 1
  ctr[0] += 1ull;
}

void dft_enqueue(const DfTrial& m, cudaStream_t st) {
  const int nv = m.K - m.nmin + 1;
  for (int which = 0; which < 2; ++which) {
    dft_begin_kernel<<<1, 32, 0, st>>>(m.sdev, m.ctr, which);
    cudaMemsetAsync(m.q, 0, (size_t)8 * m.V * 4, st);
    DfWalkSampArgs a{};
    a.w.pred = m.pred;
    a.w.succ = m.succ;
    a.w.g = m.g + (size_t)which * DF_RANK;
    a.w.cand_tok = m.cand_tok + which * DF_KSEL;
    a.w.cand_val = m.cand_val + which * DF_KSEL;
    a.w.anchor_ptr = m.anchors + which;
    a.w.rows = m.K;
    a.w.draft = m.sdev->draft;
    a.w.conf = m.sdev->conf;
    a.w.n_prod = &m.sdev->n_prod;
    a.w.scores = m.wscores;
    a.w.idx = m.widx;
    a.sp = m.sp;
    a.q = m.q;
    a.qstride = m.V;
    a.posp = &m.sdev->pos;
    df_walk_sample(a, st);
    for (int v = 0; v < nv; ++v) {
      const int T = m.nmin + v + 1;
      cudaMemcpyAsync(m.wdev, m.sdev, sizeof(SpecDev), cudaMemcpyDeviceToDevice, st);
      dft_vtok_kernel<<<1, 32, 0, st>>>(m.wdev, m.vtok, m.K);
      SampArgs sa{};
      sa.logits = m.plog + (size_t)which * m.V;
      sa.V = m.V;
      sa.sp = m.sp;
      sa.counts = m.counts;
      sa.pbits = m.pbits;
      sa.vtok = m.vtok;
      sa.T = T;
      sa.dev_ctr = m.wdev;
      sa.pos_fixed = -1;
      sa.scr = m.scr;
      sa.pacc = m.pacc;
      sa.res = m.res;
      sa.full = m.full;
      sa.q = m.q;
      sa.qstride = m.V;
      sample_rows(sa, st);
      spec_accept_samp(m.wdev, m.vtok, m.am_tok, T, m.sp, nullptr, m.pacc, m.res, m.full, st);
      dft_collect_kernel<<<1, 32, 0, st>>>(m.wdev, m.am_tok, m.recv, v * 2 + which);
    }
    dft_select_kernel<<<1, 32, 0, st>>>(m.sdev, m.q, m.V, m.K, m.rule, m.tau, m.cpar, m.nmin, which, m.nsel, m.recv, m.rec, m.hn);
  }
  dft_final_kernel<<<1, 32, 0, st>>>(m.rec, m.V, m.h1, m.h2, m.hc, m.h3, m.ctr);
}
}  // namespace

void df_sample_test(const uint16_t* plog, int L, int V, const int32_t* cand_tok, const float* cand_val, const uint16_t* g, const uint16_t* pred,
                    const uint16_t* succ, const int32_t* anchors, int K, int n_trials, const SampDev& sp, int rule, float tau, float cpar, unsigned long long* h1,
                    unsigned long long* h2, unsigned long long* hc, unsigned long long* h3, unsigned long long* hn) {
  if (K < 1 || K > 7 || L < K + 2 || V > 4096) throw std::runtime_error("df_sample_test: bad shape");
  if (rule < 0 || rule > 4) throw std::runtime_error("df_sample_test: bad rule");
  std::vector<void*> bufs;
  struct Free {
    std::vector<void*>& b;
    ~Free() {
      cudaDeviceSynchronize();
      for (void* p : b) cudaFree(p);
    }
  } fr{bufs};
  struct Rel {  // destroyed before `fr`: give the K2 sampler lanes of the scr buffers back
    std::vector<const float*> v;
    ~Rel() {
      cudaDeviceSynchronize();
      for (const float* p : v) sample_rows_release(p);
    }
  } rel;
  auto take = [&](size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("df_sample_test: cudaMalloc");
    bufs.push_back(p);
    cudaMemset(p, 0, n);
    return p;
  };
  auto up = [&](const void* h, size_t n) {
    void* p = take(n);
    cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
    return p;
  };
  DfTrial base{};
  base.V = V;
  base.K = K;
  base.L = L;
  base.rule = rule;
  base.nmin = rule == DF_RULE_FIXED ? K : 1;  // the fixed rule runs one variant (T = K + 1): the S3 gates unchanged
  base.tau = tau;
  base.cpar = cpar;
  base.plog = static_cast<const bf16*>(up(plog, (size_t)L * V * 2));
  base.cand_tok = static_cast<const int32_t*>(up(cand_tok, (size_t)L * DF_KSEL * 4));
  base.cand_val = static_cast<const float*>(up(cand_val, (size_t)L * DF_KSEL * 4));
  base.g = static_cast<const bf16*>(up(g, (size_t)L * DF_RANK * 2));
  base.pred = static_cast<const bf16*>(up(pred, (size_t)V * DF_RANK * 2));
  base.succ = static_cast<const bf16*>(up(succ, (size_t)V * DF_RANK * 2));
  base.anchors = static_cast<const int32_t*>(up(anchors, 2 * 4));
  base.sp = static_cast<const SampDev*>(up(&sp, sizeof sp));
  base.counts = static_cast<const int32_t*>(take((size_t)V * 4));
  base.pbits = static_cast<const uint32_t*>(take((size_t)(V / 32 + 2) * 4));
  base.h1 = reinterpret_cast<unsigned long long*>(take((size_t)V * 8));
  base.h2 = reinterpret_cast<unsigned long long*>(take((size_t)V * V * 8));
  base.hc = reinterpret_cast<unsigned long long*>(take(16 * 8));
  base.h3 = reinterpret_cast<unsigned long long*>(take((size_t)V * 8));
  base.hn = reinterpret_cast<unsigned long long*>(take(16 * 8));
  constexpr int LANES = 8;
  const int per = (n_trials + LANES - 1) / LANES;
  std::vector<DfTrial> lane(LANES, base);
  std::vector<cudaStream_t> st(LANES);
  std::vector<cudaGraphExec_t> ge(LANES);
  const int nv = K - base.nmin + 1;
  for (int i = 0; i < LANES; ++i) {
    DfTrial& m = lane[i];
    m.sdev = static_cast<SpecDev*>(take(sizeof(SpecDev)));
    m.wdev = static_cast<SpecDev*>(take(sizeof(SpecDev)));
    m.recv = static_cast<int32_t*>(take((size_t)nv * 2 * 10 * 4));
    m.nsel = static_cast<int32_t*>(take(2 * 4));
    m.vtok = static_cast<int32_t*>(take(16 * 4));
    m.am_tok = static_cast<int32_t*>(take(16 * 4));
    m.scr = static_cast<float*>(take((size_t)8 * V * 4));
    rel.v.push_back(m.scr);
    m.q = static_cast<float*>(take((size_t)8 * V * 4));
    m.pacc = static_cast<float*>(take(64 * 4));
    m.res = reinterpret_cast<int32_t*>(m.pacc) + 8;
    m.full = reinterpret_cast<int32_t*>(m.pacc) + 16;
    m.wscores = static_cast<float*>(take(8 * DF_KSEL * 4));
    m.widx = static_cast<int32_t*>(take(8 * 4));
    m.ctr = reinterpret_cast<unsigned long long*>(take(8));
    const unsigned long long c0 = (unsigned long long)i * (unsigned long long)per;
    cudaMemcpy(m.ctr, &c0, 8, cudaMemcpyHostToDevice);
    m.rec = static_cast<int32_t*>(take(20 * 4));
    cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking);
    cudaGraph_t gr;
    cudaStreamBeginCapture(st[i], cudaStreamCaptureModeThreadLocal);
    dft_enqueue(m, st[i]);
    cudaStreamEndCapture(st[i], &gr);
    const cudaError_t ie = cudaGraphInstantiate(&ge[i], gr, 0);
    cudaGraphDestroy(gr);
    if (ie != cudaSuccess) throw std::runtime_error(std::string("df_sample_test: graph: ") + cudaGetErrorString(ie));
  }
  for (int t = 0; t < per; ++t)
    for (int i = 0; i < LANES; ++i) cudaGraphLaunch(ge[i], st[i]);
  cudaDeviceSynchronize();
  const cudaError_t e = cudaGetLastError();
  for (int i = 0; i < LANES; ++i) {
    cudaGraphExecDestroy(ge[i]);
    cudaStreamDestroy(st[i]);
  }
  if (e != cudaSuccess) throw std::runtime_error(std::string("df_sample_test: ") + cudaGetErrorString(e));
  cudaMemcpy(h1, base.h1, (size_t)V * 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(h2, base.h2, (size_t)V * V * 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(hc, base.hc, 16 * 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(h3, base.h3, (size_t)V * 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(hn, base.hn, 16 * 8, cudaMemcpyDeviceToHost);
}

}  // namespace q4m
