// Exact speculative rejection sampling for qwen4_moe. The drafter's drafts are
// deterministic (argmax), so the accept probability is p(draft) and the residual is p without the draft: the emitted tokens follow the processed
// target distribution (penalties -> temperature -> min_p -> top_k -> top_p, the vLLM order) exactly. The processed rows come from the T verify rows'
// logits, which are bitwise the T = 1 logits, so sampling with and without speculation draws from the same distribution.
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>
#include <stdexcept>
#include <string>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/spec_accept.cuh"

namespace q4m {
// ------------------------------------------------------------------------------------------------ sampling
// Processed distribution of a logits row (vLLM order: penalties, temperature, min_p, top_k, top_p), the
// exact speculative rejection rule for a deterministic (argmax) draft, and the T = 1 sampled step end.
namespace {
enum { PH_ACC = 0, PH_RES = 1, PH_FULL = 2, PH_DRAFT = 3 };

// Philox4x32-10 keyed by the 64-bit seed; counter = (index of the generated token, purpose, 0, const). Uniform in [0, 1).
__device__ __forceinline__ float philox_u(uint64_t seed, uint32_t idx, uint32_t purpose) {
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

// The acceptance rule shared by the production kernel and the spec_accept_test seam. Row t (t < T - 1) judges the draft
// vtok[t + 1] with probability pacc[t] = p_t(draft); on the first rejection the token is res[t] (a sample of p_t without the
// draft); if every draft is accepted the bonus token is full[T - 1]. A deterministic draft has q = point mass, so the accept
// probability min(1, p / q) is p(x) and the residual norm(max(0, p - q)) is p without x: exact. pos = DevCtr.pos of row 0; the
// uniforms are indexed by the position of the token being decided (pos + t + 1), so no two decisions share one.
__device__ __forceinline__ int spec_decide(const float* pacc, const int32_t* res, const int32_t* full, const int32_t* vtok,
                                           int T, uint64_t seed, int pos, int32_t* e) {
  int n_acc = 0;
  while (n_acc < T - 1 && philox_u(seed, (uint32_t)(pos + n_acc + 1), PH_ACC) < pacc[n_acc]) ++n_acc;
  for (int i = 0; i < n_acc; ++i) e[i] = vtok[i + 1];
  e[n_acc] = n_acc < T - 1 ? res[n_acc] : full[T - 1];
  return n_acc;
}

__device__ __forceinline__ uint32_t f2key(float x) {  // order-preserving
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// M1 residual weight of a token with target exponent e = exp(l - mx), normaliser Z and drafter probability q: max(p - q, 0). One definition for the chunk
// sums and the pick, so the two passes agree bitwise.
__device__ __forceinline__ float m1_resid(float e, float Z, float q) { return fmaxf(__fsub_rn(__fdiv_rn(e, Z), q), 0.f); }

__device__ __forceinline__ float blk_max(float v, float* sred) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = sred[0];
  for (int w = 1; w < 32; ++w) r = fmaxf(r, sred[w]);
  return r;
}

struct RadixSh {
  unsigned long long h[256];
  unsigned long long above;
  double target;
  int pick;
};

// Threshold key thr of the radix select over the finite entries of l[0..V): kept = key >= thr. Weight 1 (top-k: the k-th largest
// value, param = k) or the fixed-point mass exp(l - mx) 2^40 (top-p: the lowest value v with mass(> v) < p * mass(all), param =
// p). Four 8-bit passes; all accumulation is in integers, so the result does not depend on thread scheduling. 0 = keep all.
template <bool MASS>
__device__ uint32_t radix_thr(const float* l, int V, float mx, double param, RadixSh& sh, unsigned long long tot_override) {
  const int tid = threadIdx.x;
  uint32_t prefix = 0;
  unsigned long long above = 0;
  if (tid == 0) sh.target = param;
#pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    if (tid < 256) sh.h[tid] = 0ull;
    __syncthreads();
    for (int i = tid; i < V; i += 1024) {
      const float x = l[i];
      if (x == -INFINITY) continue;
      const uint32_t k = f2key(x);
      if (pass == 0 || (k >> (shift + 8)) == (prefix >> (shift + 8))) {
        const unsigned long long w = MASS ? __float2ull_rn(expf(x - mx) * 1099511627776.0f) : 1ull;
        atomicAdd(&sh.h[(k >> shift) & 255u], w);
      }
    }
    __syncthreads();
    if (tid == 0) {
      if (MASS && pass == 0) {
        unsigned long long tot = tot_override;  // 6e.7: the caller's exact total of the kept finite entries (0 = take pass 0's)
        if (tot == 0ull)
          for (int b = 0; b < 256; ++b) tot += sh.h[b];
        sh.target = param * (double)tot;
      }
      int pick = -1;
      unsigned long long ab = above;
      for (int b = 255; b >= 0; --b) {
        const unsigned long long hb = sh.h[b];
        if (hb == 0ull) continue;
        if ((double)(ab + hb) >= sh.target) {
          pick = b;
          break;
        }
        ab += hb;
      }
      sh.pick = pick;
      sh.above = ab;
    }
    __syncthreads();
    const int pick = sh.pick;
    const unsigned long long ab_new = sh.above;
    __syncthreads();
    if (pick < 0) return 0u;  // the target is not reached (fewer than k entries): keep everything
    prefix |= (uint32_t)pick << shift;
    above = ab_new;
  }
  return prefix;
}

// 6e.7 test statistics (SAMP_F_STATS): [0] rows with top_k or top_p, [1] rows with top_k, [2] fast top_k, [3] rows with top_p
// (after top_k), [4] fast top_p, [5] rows whose hl set overflowed 2048.
__device__ unsigned long long g_samp_stats[8];

// Integer fixed-point mass sum of hl[0..n) (the radix's per-element expression): integer adds are associative, so any order
// of the warp / atomic combination gives the same value.
__device__ unsigned long long hl_mass(const float* hl, int n, float mx, unsigned long long* sm) {
  if (threadIdx.x == 0) *sm = 0ull;
  __syncthreads();
  unsigned long long m = 0;
  for (int j = threadIdx.x; j < n; j += 1024) {
    const float x = hl[j];
    if (x != -INFINITY) m += __float2ull_rn(expf(x - mx) * 1099511627776.0f);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m += __shfl_xor_sync(0xffffffffu, m, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(sm, m);
  __syncthreads();
  const unsigned long long r = *sm;
  __syncthreads();
  return r;
}

__global__ void __launch_bounds__(1024) sample_rows_kernel(const SampArgs a) {
  __shared__ RadixSh rsh;
  __shared__ float hl[2048];
  __shared__ int n_hl_s, n_fin_s, nc_s[3];
  __shared__ unsigned long long mass_s;
  __shared__ float sred[32];
  __shared__ float cs[1024], cumF[1025], cumR[1025];
  __shared__ int dtok[TMAX], own_a, last_pos;  // review 4 (H6): the fallback kernel also takes T = 9..16
  const int tid = threadIdx.x, t = blockIdx.x, V = a.V, T = a.T;
  const bf16* row = a.logits + (size_t)t * V;
  float* l = a.scr + (size_t)t * V;
  const SampDev sp = *a.sp;
  if (tid < TMAX) dtok[tid] = (a.vtok && tid < T) ? a.vtok[tid] : -1;
  __syncthreads();
  const int pos = a.pos_fixed >= 0 ? a.pos_fixed : static_cast<const SpecDev*>(a.dev_ctr)->pos;
  // 1. penalties (counts of the generated tokens + the drafts before this row), temperature
  const bool gpen = (sp.flags & SAMP_F_GREEDY_PEN) != 0;
  float mx = -INFINITY;
  for (int i = tid; i < V; i += 1024) {
    // 6e.0: ids >= v_valid are padding of the model vocabulary (no tokenizer entry): never sampled, zero probability. (The plain
    // greedy argmax is not masked: padded rows never win it in practice.)
    if (i >= sp.v_valid) {
      l[i] = -INFINITY;
      continue;
    }
    float x = ldbf(row + i);
    int cnt = a.counts[i];
    for (int j = 1; j <= t; ++j) cnt += dtok[j] == i;
    if (sp.rep != 1.0f) {
      const bool inp = (a.pbits[i >> 5] >> (i & 31)) & 1u;
      if (inp || cnt > 0) x = x > 0.f ? x / sp.rep : x * sp.rep;
    }
    if (sp.freq != 0.f) x = __fsub_rn(x, __fmul_rn(sp.freq, (float)cnt));
    if (sp.pres != 0.f && cnt > 0) x = __fsub_rn(x, sp.pres);
    if (!gpen) x = x / sp.temperature;
    l[i] = x;
    mx = fmaxf(mx, x);
  }
  mx = blk_max(mx, sred);
  if (gpen) {
    // 6e.0: temperature 0 with penalties = argmax of the penalised logits (value descending, index ascending). With a
    // one-hot p the rule "accept iff u < pacc" accepts exactly when the draft is the argmax, and the residual is the argmax.
    __shared__ int sidx[32];
    float bv = -INFINITY;
    int bi = V;
    for (int i = tid; i < V; i += 1024)
      if (l[i] > bv) {  // strict: ascending i keeps the lowest index of a tie
        bv = l[i];
        bi = i;
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    __syncthreads();
    if ((tid & 31) == 0) {
      sred[tid >> 5] = bv;
      sidx[tid >> 5] = bi;
    }
    __syncthreads();
    int am = sidx[0];
    float av = sred[0];
    for (int w = 1; w < 32; ++w)
      if (sred[w] > av || (sred[w] == av && sidx[w] < am)) {
        av = sred[w];
        am = sidx[w];
      }
    if (am >= V) am = 0;  // every entry masked (cannot happen: v_valid >= 1)
    const int dx = t + 1 < T ? dtok[t + 1] : -1;
    if (tid == 0) {
      if (dx >= 0) {
        a.pacc[t] = (am == dx) ? 1.f : 0.f;
        a.res[t] = am;
      } else {
        a.full[t] = am;
      }
    }
    if (a.pdump)
      for (int i = tid; i < V; i += 1024) a.pdump[(size_t)t * V + i] = (i == am) ? 1.f : 0.f;
    return;
  }
  // 2. min_p, top_k, top_p (thresholds on the processed logits; masked entries become -inf)
  if (sp.min_p > 0.f)
    for (int i = tid; i < V; i += 1024)
      if (expf(l[i] - mx) < sp.min_p) l[i] = -INFINITY;
  __syncthreads();
  // 6e.7: exact restricted select. hl = every finite entry with l >= mx - c, c = 20 / 32 / 48 (the smallest that holds the k-th largest, if at most 2048 entries); every entry
  // outside hl is strictly below every hl entry. A radix bin above the picked one then holds hl entries only, so if the
  // crossing element (the k-th largest, or the top-p boundary element) is in hl, every pass picks the same bin with the same
  // `above` as the full-vocabulary select and the threshold key is identical. Per-element fixed-point masses are identical
  // and integer sums are associative, so the total `tot` (the full path's pass-0 sum) is identical. The top_k fast path needs
  // n_hl >= k (the k-th largest is in hl); the top_p fast path needs the kept set to lie inside hl and the hl mass to reach
  // top_p * tot (the boundary element is then in hl, in every pass: the hl-only cumulative bin sums reach the target at the
  // bin where the full ones do). Everything downstream (the mask passes, Z, CDF, outputs) is untouched, so the result is
  // bitwise equal to the full path (SAMP_F_FULL_RADIX forces it; the A/B check compares them).
  const bool do_k = sp.top_k > 0 && sp.top_k < V, do_p = sp.top_p < 1.0f;
  bool hl_fast = false;  // hl is the complete kept set so far
  unsigned long long tot_all = 0, tot_kept = 0;
  int n_hl = 0, n_fin = 0;
  if ((do_k || do_p) && !(sp.flags & SAMP_F_FULL_RADIX)) {
    if (tid == 0) {
      n_hl_s = 0;
      n_fin_s = 0;
      mass_s = 0ull;
      nc_s[0] = nc_s[1] = nc_s[2] = 0;
    }
    __syncthreads();
    // pass A: finite count, fixed-point mass, and the counts of entries within 20 / 32 / 48 of the maximum
    unsigned long long m = 0;
    int nf = 0, nc[3] = {0, 0, 0};
    for (int i = tid; i < V; i += 1024) {
      const float x = l[i];
      if (x == -INFINITY) continue;
      ++nf;
      m += __float2ull_rn(expf(x - mx) * 1099511627776.0f);
      nc[0] += x >= mx - 20.f;
      nc[1] += x >= mx - 32.f;
      nc[2] += x >= mx - 48.f;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      m += __shfl_xor_sync(0xffffffffu, m, o);
      nf += __shfl_xor_sync(0xffffffffu, nf, o);
      nc[0] += __shfl_xor_sync(0xffffffffu, nc[0], o);
      nc[1] += __shfl_xor_sync(0xffffffffu, nc[1], o);
      nc[2] += __shfl_xor_sync(0xffffffffu, nc[2], o);
    }
    if ((tid & 31) == 0) {
      atomicAdd(&mass_s, m);
      atomicAdd(&n_fin_s, nf);
      atomicAdd(&nc_s[0], nc[0]);
      atomicAdd(&nc_s[1], nc[1]);
      atomicAdd(&nc_s[2], nc[2]);
    }
    __syncthreads();
    n_fin = n_fin_s;
    tot_all = mass_s;
    // The window: the smallest cutoff that holds the k-th largest (or every finite entry when there are fewer than k) and at
    // most 2048 entries; top_p alone uses the 20-window.
    const int need = do_k ? min(sp.top_k, n_fin) : 0;
    int sel = -1;
    for (int c = 0; c < 3 && sel < 0; ++c)
      if (nc_s[c] >= need && nc_s[c] <= 2048) sel = c;
    n_hl = sel >= 0 ? nc_s[sel] : nc_s[2];
    hl_fast = sel >= 0;
    if (hl_fast) {
      const float cut = mx - (sel == 0 ? 20.f : sel == 1 ? 32.f : 48.f);
      for (int i = tid; i < V; i += 1024) {  // pass B: compact the window
        const float x = l[i];
        if (x != -INFINITY && x >= cut) hl[atomicAdd(&n_hl_s, 1)] = x;
      }
    }
    __syncthreads();
  }
  const bool stats = (sp.flags & SAMP_F_STATS) != 0 && tid == 0 && (do_k || do_p);
  if (stats) {
    atomicAdd(&g_samp_stats[0], 1ull);
    if (do_k) atomicAdd(&g_samp_stats[1], 1ull);
    if ((do_k || do_p) && !(sp.flags & SAMP_F_FULL_RADIX) && !hl_fast) atomicAdd(&g_samp_stats[5], 1ull);
  }
  if (do_k) {
    uint32_t thr;
    if (hl_fast && n_hl >= sp.top_k) {
      thr = radix_thr<false>(hl, n_hl, mx, (double)sp.top_k, rsh, 0ull);
      for (int j = tid; j < n_hl; j += 1024)
        if (f2key(hl[j]) < thr) hl[j] = -INFINITY;
      __syncthreads();
      tot_kept = hl_mass(hl, n_hl, mx, &mass_s);
      if (stats) atomicAdd(&g_samp_stats[2], 1ull);
    } else if (hl_fast && n_fin == n_hl) {
      // fewer than k finite entries exist and hl holds all of them: the full select finds no k-th largest and keeps everything
      // (thr = 0), and the kept set (hl) is unchanged.
      thr = 0u;
      tot_kept = tot_all;
      if (stats) atomicAdd(&g_samp_stats[2], 1ull);
    } else {
      hl_fast = false;
      thr = radix_thr<false>(l, V, mx, (double)sp.top_k, rsh, 0ull);
    }
    if (thr)
      for (int i = tid; i < V; i += 1024)
        if (l[i] != -INFINITY && f2key(l[i]) < thr) l[i] = -INFINITY;
    __syncthreads();
  } else {
    tot_kept = tot_all;
  }
  if (do_p) {
    bool fast_p = false;
    if (hl_fast) {
      const unsigned long long mh = do_k ? tot_kept : hl_mass(hl, n_hl, mx, &mass_s);
      fast_p = (double)mh >= (double)sp.top_p * (double)tot_kept;
    }
    if (stats) {
      atomicAdd(&g_samp_stats[3], 1ull);
      if (fast_p) atomicAdd(&g_samp_stats[4], 1ull);
    }
    const uint32_t thr = fast_p ? radix_thr<true>(hl, n_hl, mx, (double)sp.top_p, rsh, tot_kept)
                                : radix_thr<true>(l, V, mx, (double)sp.top_p, rsh, 0ull);
    if (thr)
      for (int i = tid; i < V; i += 1024)
        if (l[i] != -INFINITY && f2key(l[i]) < thr) l[i] = -INFINITY;
    __syncthreads();
  }
  // 3. mass over the kept set in contiguous per-thread chunks (index order): Z and the chunk prefix sums of the inverse CDF
  const int per = (V + 1023) / 1024;
  const int i0 = min(V, tid * per), i1 = min(V, i0 + per);
  const int x = t + 1 < T ? dtok[t + 1] : -1;
  const bool m1 = a.q != nullptr && x >= 0;  // M1: the draft x was drawn from q; the residual is max(p - q, 0), not p without x
  const float* qrow = m1 ? a.q + (size_t)t * a.qstride : nullptr;
  float s = 0.f, sr = 0.f;
  for (int i = i0; i < i1; ++i) {
    const float e = expf(l[i] - mx);
    s += e;
    if (i != x) sr += e;
  }
  cs[tid] = s;
  cumR[tid] = sr;  // staged: the chunk sum without the draft (differs from s only in the draft's chunk)
  __syncthreads();
  if (tid == 0) {
    float a0 = 0.f, b0 = 0.f;
    for (int j = 0; j < 1024; ++j) {
      const float sj = cs[j], rj = cumR[j];
      cumF[j] = a0;
      cumR[j] = b0;
      a0 += sj;
      b0 += rj;
    }
    cumF[1024] = a0;
    cumR[1024] = b0;
    own_a = -1;
    last_pos = -1;
  }
  __syncthreads();
  const float Z = cumF[1024];
  if (m1) {  // chunk sums and prefix of the residual weights (needs Z)
    float sr2 = 0.f;
    for (int i = i0; i < i1; ++i) sr2 += m1_resid(expf(l[i] - mx), Z, qrow[i]);
    __syncthreads();
    cumR[tid] = sr2;
    __syncthreads();
    if (tid == 0) {
      float b0 = 0.f;
      for (int j = 0; j < 1024; ++j) {
        const float rj = cumR[j];
        cumR[j] = b0;
        b0 += rj;
      }
      cumR[1024] = b0;
    }
    __syncthreads();
  }
  if (a.pdump)
    for (int i = tid; i < V; i += 1024) a.pdump[(size_t)t * V + i] = expf(l[i] - mx) / Z;
  // 4. pacc / res (rows with a draft) or full (the last row): inverse CDF over the chunks, then inside the chunk
  const bool is_full = x < 0;
  const float* cum = is_full ? cumF : cumR;
  const float tot = cum[1024];
  const float u = philox_u(sp.seed, (uint32_t)(pos + t + 1), is_full ? PH_FULL : PH_RES);
  const float target = u * tot;
  const float c0 = cum[tid], c1 = cum[tid + 1];
  if (c1 > c0) atomicMax(&last_pos, tid);
  if (target >= c0 && target < c1) own_a = tid;
  __syncthreads();
  const int own = own_a >= 0 ? own_a : last_pos;
  if (tid == 0 && own < 0 && is_full) a.full[t] = 0;  // review 3 (q10 H9): no mass at all (NaN / overflowing logits): a defined token, never an unwritten slot that samp_count_kernel indexes
  if (tid == own) {
    float acc = cum[own];
    int pick = -1, last = -1;
    for (int i = i0; i < i1; ++i) {
      if (i == x && !m1) continue;
      const float e = m1 ? m1_resid(expf(l[i] - mx), Z, qrow[i]) : expf(l[i] - mx);
      if (e > 0.f) {
        last = i;
        acc += e;
        if (acc > target) {
          pick = i;
          break;
        }
      }
    }
    if (pick < 0) pick = last;
    if (is_full) a.full[t] = pick;
    else a.res[t] = pick;
  }
  if (tid == 0 && !is_full) {
    const float px = expf(l[x] - mx) / Z;
    a.pacc[t] = m1 ? (qrow[x] > 0.f ? fminf(1.f, px / qrow[x]) : 0.f) : px;
    if (own < 0) a.res[t] = x;  // no residual mass: the draft is the whole distribution (accepted with probability 1)
  }
}


// ------------------------------------------------------------------------------------------------ K2: multi-block sampler
// The same arithmetic as sample_rows_kernel (kept above as the reference and the fallback), spread over a grid (KS_G blocks per row, rows on grid y) in a
// fixed chain of launches. What decides an outcome is reproduced exactly: the processed logits are elementwise; the maximum is order independent; the top_k /
// top_p thresholds are the radix-select order statistics (integer histograms, so any partition of the vocabulary gives the same thresholds; the old window
// fast path returns the same thresholds as its full select, which is what SAMP_F_FULL_RADIX A/B checks); the float sums keep the old 1024 contiguous chunks,
// each summed in index order by one thread, and the chunk prefix sums are added in chunk order by one thread; the pick is the old sequential scan of the owning
// chunk. So Z, the CDF, the owning chunk and the picked token are the same floats / ints as before (tools/q4m_cuda/k2_samp_test.cu compares them bit for bit).
// Exactness claim, precisely: bitwise identical to the old kernel's full-radix path (SAMP_F_FULL_RADIX) for all inputs, and to its default (2048-window) path
// for every row without +NaN logits (the window test x >= mx - c is false for NaN while n_fin and the radix count it, f2key(+NaN) sorts above +inf and
// __float2ull_rn(NaN) = 0, so the old two paths disagree on such rows; the new chain follows the full path).
constexpr int KS_G = 48;      // blocks per row on the vocabulary-wide passes
constexpr int KS_BT = 256;    // block size of every kernel except the last
constexpr int KS_NCH = 1024;  // chunks of the CDF (the old kernel's 1024 per-thread chunks)
constexpr int KS_LANES = 16;  // independent scratch lanes (one per distinct SampArgs::scr)

struct KsRS {  // radix-select state between passes
  unsigned long long above;
  double target;
  uint32_t prefix;
  int dead;  // the target was not reached: keep everything (threshold 0)
};
struct KsRow {
  float bmax[KS_G];
  float bv[KS_G];
  int bi[KS_G];
  unsigned long long hist[8][256];  // run 0 (top_k) passes 0..3, run 1 (top_p) passes 0..3
  KsRS st[10];                      // state before pass p of run r at [5 r + p]
  uint32_t thr_k, thr_p;
  float cs[KS_NCH], csr[KS_NCH], csr2[KS_NCH];
};
struct KsWs {
  KsRow row[8];
};
__device__ KsWs g_ks_ws[KS_LANES];

__device__ __forceinline__ void ks_slice(int V, int& lo, int& hi) {
  const int sl = (V + KS_G - 1) / KS_G;
  lo = min(V, (int)blockIdx.x * sl);
  hi = min(V, lo + sl);
}
__device__ __forceinline__ float ks_gmax(const KsRow& w) {
  float m = -INFINITY;
  for (int b = 0; b < KS_G; ++b) m = fmaxf(m, w.bmax[b]);
  return m;
}
__device__ __forceinline__ float ks_blkmax(float v, float* sred) {  // KS_BT threads
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = sred[0];
  for (int i = 1; i < KS_BT / 32; ++i) r = fmaxf(r, sred[i]);
  return r;
}

// Resolve pass p of run `run` (its histograms are complete): the state before pass p + 1. Same rule as radix_thr: the highest non-empty bin whose cumulative
// weight (from the top, plus the weight above the earlier prefix) reaches the target; the mass target is top_p * (the sum of pass 0). KS_BT threads, bin = tid.
template <bool MASS>
__device__ KsRS ks_resolve(const KsRow& w, int run, int p, double param) {
  __shared__ unsigned long long sw[KS_BT / 32];
  __shared__ int s_pick;
  __shared__ unsigned long long s_above;
  __shared__ double s_target;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const KsRS in = w.st[run * 5 + p];
  const unsigned long long hb = w.hist[run * 4 + p][tid];
  unsigned long long sfx = hb;  // inclusive suffix sum inside the warp (from the top bin down)
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned long long v = __shfl_down_sync(0xffffffffu, sfx, o);
    if (lane + o < 32) sfx += v;
  }
  if (lane == 0) sw[wid] = sfx;  // the warp total
  if (tid == 0) {
    s_pick = -1;
    s_above = 0ull;
  }
  __syncthreads();
  unsigned long long hi_sum = 0ull;  // bins of the warps above this one
  for (int k = wid + 1; k < KS_BT / 32; ++k) hi_sum += sw[k];
  if (tid == 0) {
    if (MASS && p == 0) {
      unsigned long long tot = 0ull;
      for (int k = 0; k < KS_BT / 32; ++k) tot += sw[k];
      s_target = param * (double)tot;
    } else {
      s_target = in.target;
    }
  }
  __syncthreads();
  const double target = s_target;
  const unsigned long long incl = hi_sum + sfx;  // sum of the bins >= tid
  if (hb != 0ull && (double)(in.above + incl) >= target) atomicMax(&s_pick, tid);
  __syncthreads();
  const int pick = s_pick;
  if (pick == tid) s_above = in.above + incl - hb;
  __syncthreads();
  KsRS out;
  out.target = target;
  if (pick < 0) {
    out.dead = 1;
    out.prefix = in.prefix;
    out.above = in.above;
  } else {
    out.dead = 0;
    out.prefix = in.prefix | ((uint32_t)pick << (24 - 8 * p));
    out.above = s_above;
  }
  __syncthreads();  // the shared scratch is reused by the next call
  return out;
}

// Histogram of pass p over the block's slice of l (entries below the top_k threshold kthr, if any, count as masked). KS_BT threads.
template <bool MASS>
__device__ void ks_hist(KsRow& w, const float* l, int lo, int hi, int run, int p, const KsRS& S, float mx, uint32_t kthr) {
  // 64-bit shared atomics are compare-and-swap loops (and the bulk of the vocabulary falls into a few bins): the weight (<= 2^40) goes in three 32-bit native
  // atomics of bits 0-15, 16-31 and 32-40 (the last piece is at most 256, 9 bits). A block adds at most ceil(V / KS_G) entries, so no piece overflows 2^32
  // while that is <= 65536 (V <= KS_G * 65536, enforced in launch_sample_rows); the pieces are recombined exactly
  __shared__ uint32_t sh[3][256];
  const int tid = threadIdx.x;
  sh[0][tid] = sh[1][tid] = sh[2][tid] = 0u;
  __syncthreads();
  const int shift = 24 - 8 * p;
  for (int i = lo + tid; i < hi; i += KS_BT) {
    const float x = l[i];
    if (x == -INFINITY) continue;
    const uint32_t k = f2key(x);
    if (kthr && k < kthr) continue;
    if (p == 0 || (k >> (shift + 8)) == (S.prefix >> (shift + 8))) {
      const uint32_t bin = (k >> shift) & 255u;
      if (MASS) {
        const unsigned long long wt = __float2ull_rn(expf(x - mx) * 1099511627776.0f);
        atomicAdd(&sh[0][bin], (uint32_t)(wt & 0xFFFFull));
        atomicAdd(&sh[1][bin], (uint32_t)((wt >> 16) & 0xFFFFull));
        atomicAdd(&sh[2][bin], (uint32_t)(wt >> 32));
      } else {
        atomicAdd(&sh[0][bin], 1u);
      }
    }
  }
  __syncthreads();
  const unsigned long long v = (unsigned long long)sh[0][tid] + ((unsigned long long)sh[1][tid] << 16) + ((unsigned long long)sh[2][tid] << 32);
  if (v) atomicAdd(&w.hist[run * 4 + p][tid], v);
}

// 1. penalties, temperature; block maxima (greedy-with-penalties rows: block argmax). Also zeroes the histograms of the row.
__global__ void __launch_bounds__(KS_BT) ks_pen(const SampArgs a, int lane) {
  __shared__ float sred[KS_BT / 32];
  __shared__ int sidx[KS_BT / 32];
  __shared__ int dtok[8];
  const int tid = threadIdx.x, t = blockIdx.y, V = a.V, T = a.T;
  KsRow& w = g_ks_ws[lane].row[t];
  const bf16* row = a.logits + (size_t)t * V;
  float* l = a.scr + (size_t)t * V;
  const SampDev sp = *a.sp;
  if (tid < 8) dtok[tid] = (a.vtok && tid < T) ? a.vtok[tid] : -1;
  {
    const int idx = blockIdx.x * KS_BT + tid;
    if (idx < 8 * 256) (&w.hist[0][0])[idx] = 0ull;
  }
  __syncthreads();
  const bool gpen = (sp.flags & SAMP_F_GREEDY_PEN) != 0;
  float mx = -INFINITY, bv = -INFINITY;
  int bi = V;
  int lo, hi;
  ks_slice(V, lo, hi);
  for (int i = lo + tid; i < hi; i += KS_BT) {
    if (i >= sp.v_valid) {
      l[i] = -INFINITY;
      continue;
    }
    float x = ldbf(row + i);
    int cnt = a.counts[i];
    for (int j = 1; j <= t; ++j) cnt += dtok[j] == i;
    if (sp.rep != 1.0f) {
      const bool inp = (a.pbits[i >> 5] >> (i & 31)) & 1u;
      if (inp || cnt > 0) x = x > 0.f ? x / sp.rep : x * sp.rep;
    }
    if (sp.freq != 0.f) x = __fsub_rn(x, __fmul_rn(sp.freq, (float)cnt));
    if (sp.pres != 0.f && cnt > 0) x = __fsub_rn(x, sp.pres);
    if (!gpen) x = x / sp.temperature;
    l[i] = x;
    mx = fmaxf(mx, x);
    if (x > bv) {  // strict: ascending i keeps the lowest index of a tie
      bv = x;
      bi = i;
    }
  }
  mx = ks_blkmax(mx, sred);
  if (tid == 0) w.bmax[blockIdx.x] = mx;
  if (gpen) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    __syncthreads();  // sred was read by every thread above
    if ((tid & 31) == 0) {
      sred[tid >> 5] = bv;
      sidx[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      int am = sidx[0];
      float av = sred[0];
      for (int k = 1; k < KS_BT / 32; ++k)
        if (sred[k] > av || (sred[k] == av && sidx[k] < am)) {
          av = sred[k];
          am = sidx[k];
        }
      w.bv[blockIdx.x] = av;
      w.bi[blockIdx.x] = am;
    }
  }
}

// 2. min_p mask (written to l) and pass 0 of the top_k radix select.
__global__ void __launch_bounds__(KS_BT) ks_k0(const SampArgs a, int lane) {
  __shared__ uint32_t sh[256];
  const int tid = threadIdx.x, t = blockIdx.y, V = a.V;
  const SampDev sp = *a.sp;
  if (sp.flags & SAMP_F_GREEDY_PEN) return;
  const bool do_k = sp.top_k > 0 && sp.top_k < V;
  const bool mp = sp.min_p > 0.f;
  if (!do_k && !mp) return;
  KsRow& w = g_ks_ws[lane].row[t];
  float* l = a.scr + (size_t)t * V;
  const float mx = ks_gmax(w);
  sh[tid] = 0u;
  __syncthreads();
  int lo, hi;
  ks_slice(V, lo, hi);
  for (int i = lo + tid; i < hi; i += KS_BT) {
    float x = l[i];
    if (mp && expf(x - mx) < sp.min_p) {
      x = -INFINITY;
      l[i] = x;
    }
    if (do_k && x != -INFINITY) atomicAdd(&sh[(f2key(x) >> 24) & 255u], 1u);
  }
  __syncthreads();
  if (do_k && sh[tid]) atomicAdd(&w.hist[0][tid], (unsigned long long)sh[tid]);
  if (do_k && blockIdx.x == 0 && tid == 0) {
    KsRS s0;
    s0.above = 0ull;
    s0.target = (double)sp.top_k;
    s0.prefix = 0u;
    s0.dead = 0;
    w.st[0] = s0;
  }
}

// 3. passes 1..3 of the top_k radix select.
template <int P>
__global__ void __launch_bounds__(KS_BT) ks_kp(const SampArgs a, int lane) {
  const int tid = threadIdx.x, t = blockIdx.y, V = a.V;
  const SampDev sp = *a.sp;
  if (sp.flags & SAMP_F_GREEDY_PEN) return;
  if (!(sp.top_k > 0 && sp.top_k < V)) return;
  KsRow& w = g_ks_ws[lane].row[t];
  const KsRS S = ks_resolve<false>(w, 0, P - 1, (double)sp.top_k);
  if (blockIdx.x == 0 && tid == 0) w.st[P] = S;
  if (S.dead) return;
  int lo, hi;
  ks_slice(V, lo, hi);
  ks_hist<false>(w, a.scr + (size_t)t * V, lo, hi, 0, P, S, 0.f, 0u);
}

// 4. the top_k threshold; pass 0 of the top_p radix select (masses over the entries that pass top_k).
__global__ void __launch_bounds__(KS_BT) ks_p0(const SampArgs a, int lane) {
  const int tid = threadIdx.x, t = blockIdx.y, V = a.V;
  const SampDev sp = *a.sp;
  if (sp.flags & SAMP_F_GREEDY_PEN) return;
  KsRow& w = g_ks_ws[lane].row[t];
  const bool do_k = sp.top_k > 0 && sp.top_k < V, do_p = sp.top_p < 1.0f;
  uint32_t thr_k = 0u;
  if (do_k) {
    const KsRS S = ks_resolve<false>(w, 0, 3, (double)sp.top_k);
    thr_k = S.dead ? 0u : S.prefix;
  }
  if (blockIdx.x == 0 && tid == 0) w.thr_k = thr_k;
  if (!do_p) return;
  const float mx = ks_gmax(w);
  int lo, hi;
  ks_slice(V, lo, hi);
  KsRS s0;
  s0.above = 0ull;
  s0.target = (double)sp.top_p;
  s0.prefix = 0u;
  s0.dead = 0;
  ks_hist<true>(w, a.scr + (size_t)t * V, lo, hi, 1, 0, s0, mx, thr_k);
  if (blockIdx.x == 0 && tid == 0) w.st[5] = s0;
}

// 5. passes 1..3 of the top_p radix select.
template <int P>
__global__ void __launch_bounds__(KS_BT) ks_pp(const SampArgs a, int lane) {
  const int tid = threadIdx.x, t = blockIdx.y, V = a.V;
  const SampDev sp = *a.sp;
  if (sp.flags & SAMP_F_GREEDY_PEN) return;
  if (!(sp.top_p < 1.0f)) return;
  KsRow& w = g_ks_ws[lane].row[t];
  const KsRS S = ks_resolve<true>(w, 1, P - 1, (double)sp.top_p);
  if (blockIdx.x == 0 && tid == 0) w.st[5 + P] = S;
  if (S.dead) return;
  const float mx = ks_gmax(w);
  int lo, hi;
  ks_slice(V, lo, hi);
  ks_hist<true>(w, a.scr + (size_t)t * V, lo, hi, 1, P, S, mx, w.thr_k);
}

// 6. thresholds applied to l, then the chunk sums: chunk j = [j * per, (j + 1) * per), summed in index order by one thread (the old kernel's thread j).
// cs: every kept entry; csr: without the draft x (the residual of a point-mass draft).
__global__ void __launch_bounds__(KS_BT) ks_sum(const SampArgs a, int lane) {
  const int tid = threadIdx.x, t = blockIdx.y, V = a.V, T = a.T;
  const SampDev sp = *a.sp;
  if (sp.flags & SAMP_F_GREEDY_PEN) return;
  KsRow& w = g_ks_ws[lane].row[t];
  float* l = a.scr + (size_t)t * V;
  uint32_t thr_p = 0u;
  if (sp.top_p < 1.0f) {
    const KsRS S = ks_resolve<true>(w, 1, 3, (double)sp.top_p);
    thr_p = S.dead ? 0u : S.prefix;
  }
  const uint32_t thr_k = w.thr_k;
  if (blockIdx.x == 0 && tid == 0) w.thr_p = thr_p;
  const float mx = ks_gmax(w);
  const int x = (a.vtok && t + 1 < T) ? a.vtok[t + 1] : -1;
  const int per = (V + 1023) / 1024;
  const int j = blockIdx.x * KS_BT + tid;
  const int i0 = min(V, j * per), i1 = min(V, i0 + per);
  const uint32_t thr = max(thr_k, thr_p);
  float s = 0.f, sr = 0.f;
  int i = i0;
  for (; i + 8 <= i1; i += 8) {  // loads in batches of 8 (latency), adds in index order
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = l[i + k];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (thr && v[k] != -INFINITY && f2key(v[k]) < thr) {
        v[k] = -INFINITY;
        l[i + k] = v[k];
      }
      const float e = expf(v[k] - mx);
      s += e;
      if (i + k != x) sr += e;
    }
  }
  for (; i < i1; ++i) {
    float v = l[i];
    if (thr && v != -INFINITY && f2key(v) < thr) {
      v = -INFINITY;
      l[i] = v;
    }
    const float e = expf(v - mx);
    s += e;
    if (i != x) sr += e;
  }
  w.cs[j] = s;
  w.csr[j] = sr;
}

// 7. (M1 rows) chunk sums of the residual weights max(p - q, 0), which need Z (the chunk sums added in chunk order).
__global__ void __launch_bounds__(KS_BT) ks_m1(const SampArgs a, int lane) {
  __shared__ float s_Z;
  const int tid = threadIdx.x, t = blockIdx.y, V = a.V, T = a.T;
  const SampDev sp = *a.sp;
  if (sp.flags & SAMP_F_GREEDY_PEN) return;
  const int x = (a.vtok && t + 1 < T) ? a.vtok[t + 1] : -1;
  if (x < 0) return;
  KsRow& w = g_ks_ws[lane].row[t];
  if (tid == 0) {
    float a0 = 0.f;
    for (int j = 0; j < KS_NCH; ++j) a0 += w.cs[j];
    s_Z = a0;
  }
  __syncthreads();
  const float Z = s_Z;
  const float mx = ks_gmax(w);
  const float* l = a.scr + (size_t)t * V;
  const float* qrow = a.q + (size_t)t * a.qstride;
  const int per = (V + 1023) / 1024;
  const int j = blockIdx.x * KS_BT + tid;
  const int i0 = min(V, j * per), i1 = min(V, i0 + per);
  float sr2 = 0.f;
  int i = i0;
  for (; i + 8 <= i1; i += 8) {
    float v[8], qv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[k] = l[i + k];
      qv[k] = qrow[i + k];
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) sr2 += m1_resid(expf(v[k] - mx), Z, qv[k]);
  }
  for (; i < i1; ++i) sr2 += m1_resid(expf(l[i] - mx), Z, qrow[i]);
  w.csr2[j] = sr2;
}

// 8. the CDF prefix sums, the inverse-CDF pick, pacc / res / full (one block per row); greedy-with-penalties rows: the argmax.
__global__ void __launch_bounds__(1024) ks_fin(const SampArgs a, int lane) {
  __shared__ float cumF[KS_NCH + 1], cumR[KS_NCH + 1], stg[2][KS_NCH];
  __shared__ int own_a, last_pos, s_am;
  const int tid = threadIdx.x, t = blockIdx.x, V = a.V, T = a.T;
  KsRow& w = g_ks_ws[lane].row[t];
  const float* l = a.scr + (size_t)t * V;
  const SampDev sp = *a.sp;
  const int x = (a.vtok && t + 1 < T) ? a.vtok[t + 1] : -1;
  if (sp.flags & SAMP_F_GREEDY_PEN) {
    if (tid == 0) {
      int am = w.bi[0];
      float av = w.bv[0];
      for (int b = 1; b < KS_G; ++b)
        if (w.bv[b] > av || (w.bv[b] == av && w.bi[b] < am)) {
          av = w.bv[b];
          am = w.bi[b];
        }
      if (am >= V) am = 0;  // every entry masked
      s_am = am;
      if (x >= 0) {
        a.pacc[t] = (am == x) ? 1.f : 0.f;
        a.res[t] = am;
      } else {
        a.full[t] = am;
      }
    }
    __syncthreads();
    if (a.pdump)
      for (int i = tid; i < V; i += 1024) a.pdump[(size_t)t * V + i] = (i == s_am) ? 1.f : 0.f;
    return;
  }
  const bool m1 = a.q != nullptr && x >= 0;
  const bool is_full = x < 0;
  const float mx = ks_gmax(w);
  const int per = (V + 1023) / 1024;
  const int i0 = min(V, tid * per), i1 = min(V, i0 + per);
  const float* qrow = m1 ? a.q + (size_t)t * a.qstride : nullptr;
  stg[0][tid] = w.cs[tid];
  stg[1][tid] = m1 ? w.csr2[tid] : w.csr[tid];
  __syncthreads();
  if (tid == 0) {  // the chunk prefix sums in chunk order: two independent chains, in two warps
    float a0 = 0.f;
    for (int j = 0; j < KS_NCH; ++j) {
      const float sj = stg[0][j];
      cumF[j] = a0;
      a0 += sj;
    }
    cumF[KS_NCH] = a0;
    own_a = -1;
    last_pos = -1;
  }
  if (tid == 32) {
    const float* src = stg[1];
    float b0 = 0.f;
    for (int j = 0; j < KS_NCH; ++j) {
      const float rj = src[j];
      cumR[j] = b0;
      b0 += rj;
    }
    cumR[KS_NCH] = b0;
  }
  __syncthreads();
  const float Z = cumF[KS_NCH];
  if (a.pdump)
    for (int i = tid; i < V; i += 1024) a.pdump[(size_t)t * V + i] = expf(l[i] - mx) / Z;
  const float* cum = is_full ? cumF : cumR;
  const float tot = cum[KS_NCH];
  const int pos = a.pos_fixed >= 0 ? a.pos_fixed : static_cast<const SpecDev*>(a.dev_ctr)->pos;
  const float u = philox_u(sp.seed, (uint32_t)(pos + t + 1), is_full ? PH_FULL : PH_RES);
  const float target = u * tot;
  const float c0 = cum[tid], c1 = cum[tid + 1];
  if (c1 > c0) atomicMax(&last_pos, tid);
  if (target >= c0 && target < c1) own_a = tid;
  __syncthreads();
  const int own = own_a >= 0 ? own_a : last_pos;
  if (tid == 0 && own < 0 && is_full) a.full[t] = 0;  // no mass at all (NaN / overflowing logits): a defined token
  if (tid == own) {  // the old sequential scan of the owning chunk, verbatim
    float acc = cum[own];
    int pick = -1, last = -1;
    for (int i = i0; i < i1; ++i) {
      if (i == x && !m1) continue;
      const float e = m1 ? m1_resid(expf(l[i] - mx), Z, qrow[i]) : expf(l[i] - mx);
      if (e > 0.f) {
        last = i;
        acc += e;
        if (acc > target) {
          pick = i;
          break;
        }
      }
    }
    if (pick < 0) pick = last;
    if (is_full) a.full[t] = pick;
    else a.res[t] = pick;
  }
  if (tid == 0 && !is_full) {
    const float px = expf(l[x] - mx) / Z;
    a.pacc[t] = m1 ? (qrow[x] > 0.f ? fminf(1.f, px / qrow[x]) : 0.f) : px;
    if (own < 0) a.res[t] = x;  // no residual mass: the draft is the whole distribution (accepted with probability 1)
  }
}

std::atomic<int> g_samp_old{-1};
bool samp_old_default() {
  int v = g_samp_old.load();
  if (v < 0) {
    const char* e = std::getenv("DGXI_SAMP_OLD");
    v = (e && e[0] == '1') ? 1 : 0;  // 1: the single-block reference kernel (A/B and fallback)
    g_samp_old.store(v);
  }
  return v != 0;
}
std::mutex g_ks_mu;
std::atomic<unsigned long long> g_ks_used{0}, g_ks_fallback{0};
std::vector<const float*> g_ks_lanes;
int ks_lane(const float* scr) {  // one scratch lane per distinct scr (callers on different streams use different scr); slots are reused after a release
  std::lock_guard<std::mutex> lk(g_ks_mu);
  int freeslot = -1;
  for (size_t i = 0; i < g_ks_lanes.size(); ++i) {
    if (g_ks_lanes[i] == scr) return (int)i;
    if (!g_ks_lanes[i] && freeslot < 0) freeslot = (int)i;
  }
  if (freeslot >= 0) {
    g_ks_lanes[freeslot] = scr;
    return freeslot;
  }
  if (g_ks_lanes.size() >= (size_t)KS_LANES) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      fprintf(stderr, "sample_rows: all %d K2 scratch lanes are in use, falling back to the single-block kernel (correct but slow)\n", KS_LANES);
    }
    return -1;
  }
  g_ks_lanes.push_back(scr);
  return (int)g_ks_lanes.size() - 1;
}

void launch_sample_rows(const SampArgs& a, cudaStream_t st) {
  const int lane = (a.T >= 1 && a.T <= 8 && (long long)a.V <= (long long)KS_G * 65536 && !samp_old_default()) ? ks_lane(a.scr) : -1;
  if (lane >= 0) g_ks_used.fetch_add(1);
  else g_ks_fallback.fetch_add(1);
  if (lane < 0) {
    sample_rows_kernel<<<a.T, 1024, 0, st>>>(a);
    return;
  }
  const dim3 gv(KS_G, a.T), gc(KS_NCH / KS_BT, a.T);
  ks_pen<<<gv, KS_BT, 0, st>>>(a, lane);
  ks_k0<<<gv, KS_BT, 0, st>>>(a, lane);
  ks_kp<1><<<gv, KS_BT, 0, st>>>(a, lane);
  ks_kp<2><<<gv, KS_BT, 0, st>>>(a, lane);
  ks_kp<3><<<gv, KS_BT, 0, st>>>(a, lane);
  ks_p0<<<gv, KS_BT, 0, st>>>(a, lane);
  ks_pp<1><<<gv, KS_BT, 0, st>>>(a, lane);
  ks_pp<2><<<gv, KS_BT, 0, st>>>(a, lane);
  ks_pp<3><<<gv, KS_BT, 0, st>>>(a, lane);
  ks_sum<<<gc, KS_BT, 0, st>>>(a, lane);
  if (a.q) ks_m1<<<gc, KS_BT, 0, st>>>(a, lane);
  ks_fin<<<a.T, 1024, 0, st>>>(a, lane);
}

__global__ void spec_accept_samp_kernel(SpecDev* s, const int32_t* vtok, int32_t* tok_out, int T, const SampDev* sp, int32_t* counts, const float* pacc,
                                        const int32_t* res, const int32_t* full) {
  pdl_wait();
  if (threadIdx.x != 0) return;
  int32_t e[8];
  const int n_acc = spec_decide(pacc, res, full, vtok, T, sp->seed, s->pos, e);
  accept_finish(s, e, n_acc, T, counts);
  for (int i = 0; i < T; ++i) tok_out[i] = e[i < n_acc + 1 ? i : n_acc];
}

__global__ void samp_count_kernel(const int32_t* full, int32_t* counts) {
  if (threadIdx.x == 0) counts[full[0]] += 1;
}

// ---- seam: the production decision rule on synthetic distributions ----
__device__ int cdf_pick(const float* p, int V, int skip, float u) {
  float tot = 0.f;
  for (int i = 0; i < V; ++i)
    if (i != skip) tot += p[i];
  if (!(tot > 0.f)) return skip;
  const float target = u * tot;
  float acc = 0.f;
  int last = skip;
  for (int i = 0; i < V; ++i) {
    if (i == skip || !(p[i] > 0.f)) continue;
    last = i;
    acc += p[i];
    if (acc > target) return i;
  }
  return last;
}

__global__ void spec_accept_test_kernel(const float* p, const int32_t* d, int V, int K, int n_trials, uint64_t seed,
                                        unsigned long long* h1, unsigned long long* h2, unsigned long long* hc) {
  const int trial = blockIdx.x * blockDim.x + threadIdx.x;
  if (trial >= n_trials) return;
  uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(trial + 1);  // splitmix64: the per-trial key
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  const uint64_t key = z ^ (z >> 31);
  const int G = 2, T = K + 1;
  int g = 0, tok[2] = {0, 0};
  bool first = true;
  while (g < G) {
    const int s = g;  // the cycle starts at position s; row r judges position s + r
    float pacc[8];
    int32_t res[8], full[8], vtok[9], e[8];
    vtok[0] = 0;
    for (int r = 0; r < T; ++r) {
      const float* row = p + (size_t)(s + r) * V;
      if (r < K) {
        const int x = d[s + r];
        vtok[r + 1] = x;
        pacc[r] = row[x];
        res[r] = cdf_pick(row, V, x, philox_u(key, (uint32_t)(s + r + 1), PH_RES));
      } else {
        full[r] = cdf_pick(row, V, -1, philox_u(key, (uint32_t)(s + r + 1), PH_FULL));
      }
    }
    const int n_acc = spec_decide(pacc, res, full, vtok, T, key, s, e);
    if (first) {
      atomicAdd(&hc[n_acc], 1ull);
      first = false;
    }
    for (int i = 0; i <= n_acc && g < G; ++i) tok[g++] = e[i];
  }
  atomicAdd(&h1[tok[0]], 1ull);
  atomicAdd(&h2[(size_t)tok[0] * V + tok[1]], 1ull);
}


// ------------------------------------------------------------------------------------------------ PLD2 seam: choice rules between two proposal sources
// Synthetic target rows p [L][V] (independent of the prefix, so the exact law of tokens 0, 1, 2 is p_0 x p_1 x p_2), a deterministic "MTP" proposal table dM and a "PLD" proposal table dP
// (both indexed by the last emitted token and the position = functions of the history) with widths nM / mP, and a drafter distribution q [L][V] (dense, > 0) for the M1 rules. 3-token generations in
// cycles; every cycle's source is chosen by `rule`, verified by the PRODUCTION decision code (spec_decide, cdf_pick, philox_u) with one-hot rows (q == nullptr) or q rows (Leviathan).
// rule: 0 MTP only | 1 P1 history choice | 2 P2 agreement with deterministic MTP drafts | 3 N1 agreement with a q-drawn MTP draft (M1) | 4 N2 history choice, PLD rows verified with the stale q
// | 5 N3 cycle 2 is PLD iff its own verifier uniform V_1 < 0.5 | 6 N4 PLD row i is included iff its own V_i < p_i(dP_i) | 7 P3 history choice with q-drawn MTP drafts (M1), PLD rows one-hot.
__device__ int pld_verify(const float* p, const float* q, int V, int s, int n, const int32_t* dr, uint64_t key, int32_t* e) {
  float pacc[8];
  int32_t res[8], full[8], vtok[9];
  float tmp[64];
  const int T = n + 1;
  vtok[0] = 0;
  for (int r = 0; r < T; ++r) {
    const float* row = p + (size_t)(s + r) * V;
    if (r < n) {
      const int x = dr[r];
      vtok[r + 1] = x;
      const float u = philox_u(key, (uint32_t)(s + r + 1), PH_RES);
      if (q) {
        const float* qr = q + (size_t)(s + r) * V;
        pacc[r] = fminf(1.f, row[x] / qr[x]);
        float tot = 0.f;
        for (int v = 0; v < V; ++v) {
          tmp[v] = fmaxf(row[v] - qr[v], 0.f);
          tot += tmp[v];
        }
        res[r] = tot > 0.f ? cdf_pick(tmp, V, -1, u) : cdf_pick(row, V, -1, u);
      } else {
        pacc[r] = row[x];
        res[r] = cdf_pick(row, V, x, u);
      }
    } else {
      pacc[r] = 0.f;
      res[r] = 0;
    }
    full[r] = r == n ? cdf_pick(row, V, -1, philox_u(key, (uint32_t)(s + r + 1), PH_FULL)) : 0;
  }
  return spec_decide(pacc, res, full, vtok, T, key, s, e);
}

__global__ void pld_mtp_test_kernel(const float* p, const float* q, const int32_t* dM, const int32_t* dP, const int32_t* mP, const int32_t* nM, int V, int L, int rule, int n_trials,
                                    uint64_t seed, unsigned long long* h1, unsigned long long* h2, unsigned long long* h23, unsigned long long* hfirst, unsigned long long* hsrc) {
  const int trial = blockIdx.x * blockDim.x + threadIdx.x;
  if (trial >= n_trials) return;
  uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(trial + 1);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  const uint64_t key = z ^ (z >> 31);
  const int G = 3;
  int g = 0, cyc = 0;
  int tok[3] = {0, 0, 0};
  while (g < G) {
    const int s = g;
    const int last = g ? tok[g - 1] : 0;
    const int idx = last * L + s;
    const bool qdrawn = rule == 3 || rule == 4 || rule == 7;
    int32_t dm[8], dr[8], e[8];
    const int nm = nM[idx];
    for (int r = 0; r < nm; ++r) dm[r] = qdrawn ? cdf_pick(q + (size_t)(s + r) * V, V, -1, philox_u(key, (uint32_t)(s + r + 1), PH_DRAFT)) : dM[idx * 8 + r];
    const bool hist = (((last + s) & 1) == 0);  // P1: a function of the history only
    bool pld = false;
    switch (rule) {
      case 1: case 4: case 6: case 7: pld = hist; break;
      case 2: pld = dP[idx * 8] == dM[idx * 8]; break;
      case 3: pld = dP[idx * 8] == dm[0]; break;
      case 5: pld = cyc == 0 ? hist : philox_u(key, (uint32_t)(s + 1), PH_ACC) < 0.5f; break;
      default: pld = false;
    }
    int n;
    const float* vq = nullptr;
    if (pld) {
      n = mP[idx];
      for (int r = 0; r < n; ++r) dr[r] = dP[idx * 8 + r];
      if (rule == 6) {
        int k = 0;
        while (k < n && philox_u(key, (uint32_t)(s + k + 1), PH_ACC) < p[(size_t)(s + k) * V + dr[k]]) ++k;
        n = k;
      }
      vq = rule == 4 ? q : nullptr;
    } else {
      n = nm;
      for (int r = 0; r < n; ++r) dr[r] = dm[r];
      vq = qdrawn ? q : nullptr;
    }
    const int n_acc = pld_verify(p, vq, V, s, n, dr, key, e);
    if (cyc < 3) atomicAdd(&hsrc[cyc * 2 + (pld ? 1 : 0)], 1ull);
    if (cyc == 0) atomicAdd(&hfirst[(0 * 2 + (pld ? 1 : 0)) * V + e[0]], 1ull);
    else if (cyc == 1 && s >= 1 && s <= 2) atomicAdd(&hfirst[(s * 2 + (pld ? 1 : 0)) * V + e[0]], 1ull);
    for (int i = 0; i <= n_acc && g < G; ++i) tok[g++] = e[i];
    ++cyc;
  }
  atomicAdd(&h1[tok[0]], 1ull);
  atomicAdd(&h2[(size_t)tok[0] * V + tok[1]], 1ull);
  atomicAdd(&h23[(size_t)tok[1] * V + tok[2]], 1ull);
}


// ------------------------------------------------------------------------------------------------ M1: drafts drawn from q
// q = softmax of the drafter's logits over a near-maximum window of the draft vocabulary after the target's processing (penalties on the counts and the earlier drafts, temperature,
// min_p, top_k, top_p; the same rules as sample_rows, applied to the draft vocabulary). It is written to qrow (token space; every position of the draft
// vocabulary is written, so ids outside it stay 0 from the buffer's reset). The draw is the inverse CDF in position order with the request's Philox stream.
__global__ void __launch_bounds__(1024) draft_sample_kernel(const DraftSampArgs a) {
  // q is defined on a window of the draft vocabulary: the entries within `cut` of the maximum processed logit (the smallest cut of kCuts that leaves at most
  // 2048 entries), in ascending position order (deterministic compaction), then min_p / top_k / top_p / softmax over the window. Entries outside carry less
  // than e^-cut of the maximum's weight; any fixed q is a valid proposal (the verifier uses exactly the q written here), so this only affects acceptance.
  constexpr int NW = 2048, NC = 8;
  __shared__ RadixSh rsh;
  __shared__ float sred[32];
  __shared__ float hv[NW], cs[1024], cum[1025];
  __shared__ int hi[NW], cntt[1024], nc[NC], own_a, last_pos, dtok[8];
  const float kCuts[NC] = {20.f, 14.f, 10.f, 7.f, 5.f, 3.f, 1.5f, 0.f};
  const int tid = threadIdx.x, nv = a.nv;
  pdl_wait();
  SpecDev* s = a.s;
  if (a.mode == 1 && s->act == 0) return;
  const SampDev sp = *a.sp;
  const int k = a.mode == 0 ? 0 : s->n_prod;
  if (tid < 8) dtok[tid] = tid < k ? s->draft[tid] : -1;
  if (tid < NC) nc[tid] = 0;
  __syncthreads();
  const int pos = (a.pos_fixed >= 0 ? a.pos_fixed : s->pos) + k + 1;  // the position of the draft token: the index the verifier's uniforms use for it
  float* l = a.scr;
  float* qrow = a.q + (size_t)k * a.qstride;
  const bool pen = sp.rep != 1.0f || sp.freq != 0.f || sp.pres != 0.f;
  float mx = -INFINITY;
  for (int i = tid; i < nv; i += 1024) {
    const int id = a.map ? a.map[i] : i;
    if (id >= sp.v_valid) {
      l[i] = -INFINITY;
      continue;
    }
    float x = ldbf(a.logits + i);
    if (pen) {
      int cnt = a.counts[id];
      for (int j = 0; j < k; ++j) cnt += dtok[j] == id;
      if (sp.rep != 1.0f) {
        const bool inp = (a.pbits[id >> 5] >> (id & 31)) & 1u;
        if (inp || cnt > 0) x = x > 0.f ? x / sp.rep : x * sp.rep;
      }
      if (sp.freq != 0.f) x = __fsub_rn(x, __fmul_rn(sp.freq, (float)cnt));
      if (sp.pres != 0.f && cnt > 0) x = __fsub_rn(x, sp.pres);
    }
    x = x / (sp.temperature * a.qscale);
    l[i] = x;
    mx = fmaxf(mx, x);
  }
  mx = blk_max(mx, sred);
  // q = 0 outside the window: clear the whole row first (every position of the draft vocabulary), then write the window
  for (int i = tid; i < nv; i += 1024) qrow[a.map ? a.map[i] : i] = 0.f;
  if (!(mx > -INFINITY)) {  // every id of the draft vocabulary is masked: a defined draft the verifier rejects
    if (tid == 0) {
      s->draft[k] = a.map ? a.map[0] : 0;
      s->conf[k] = 1.f;
      s->n_prod = k + 1;
    }
    return;
  }
  const int per = (nv + 1023) / 1024;
  const int i0 = min(nv, tid * per), i1 = min(nv, i0 + per);
  {  // entries per cut
    int c[NC] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = i0; i < i1; ++i) {
      const float d = mx - l[i];  // +inf for masked entries
#pragma unroll
      for (int j = 0; j < NC; ++j) c[j] += d <= kCuts[j];
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      int v = c[j];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if ((tid & 31) == 0) atomicAdd(&nc[j], v);
    }
  }
  __syncthreads();
  int sel = NC - 1;
  for (int j = 0; j < NC; ++j)
    if (nc[j] <= NW) {
      sel = j;
      break;
    }
  const float cut = kCuts[sel];
  const int n = min(nc[sel], NW);
  {  // ordered compaction of the window: per-thread counts, exclusive prefix, ordered writes
    int c = 0;
    for (int i = i0; i < i1; ++i) c += (mx - l[i]) <= cut;
    cntt[tid] = c;
  }
  __syncthreads();
  if (tid == 0) {
    int acc = 0;
    for (int j = 0; j < 1024; ++j) {
      const int c = cntt[j];
      cntt[j] = acc;
      acc += c;
    }
    own_a = -1;
    last_pos = -1;
  }
  __syncthreads();
  {
    int o = cntt[tid];
    for (int i = i0; i < i1 && o < NW; ++i)
      if ((mx - l[i]) <= cut) {
        hv[o] = l[i];
        hi[o] = i;
        ++o;
      }
  }
  __syncthreads();
  if (sp.min_p > 0.f)
    for (int j = tid; j < n; j += 1024)
      if (expf(hv[j] - mx) < sp.min_p) hv[j] = -INFINITY;
  __syncthreads();
  if (sp.top_k > 0 && sp.top_k < n) {
    const uint32_t thr = radix_thr<false>(hv, n, mx, (double)sp.top_k, rsh, 0ull);
    if (thr)
      for (int j = tid; j < n; j += 1024)
        if (hv[j] != -INFINITY && f2key(hv[j]) < thr) hv[j] = -INFINITY;
    __syncthreads();
  }
  if (sp.top_p < 1.0f) {
    const uint32_t thr = radix_thr<true>(hv, n, mx, (double)sp.top_p, rsh, 0ull);
    if (thr)
      for (int j = tid; j < n; j += 1024)
        if (hv[j] != -INFINITY && f2key(hv[j]) < thr) hv[j] = -INFINITY;
    __syncthreads();
  }
  {  // two window entries per thread: chunk sums, ordered prefix
    const float e0 = 2 * tid < n ? expf(hv[2 * tid] - mx) : 0.f;
    const float e1 = 2 * tid + 1 < n ? expf(hv[2 * tid + 1] - mx) : 0.f;
    cs[tid] = e0 + e1;
  }
  __syncthreads();
  if (tid == 0) {
    float a0 = 0.f;
    for (int j = 0; j < 1024; ++j) {
      cum[j] = a0;
      a0 += cs[j];
    }
    cum[1024] = a0;
  }
  __syncthreads();
  const float Z = cum[1024];
  for (int j = tid; j < n; j += 1024) {
    const float e = expf(hv[j] - mx);
    if (e > 0.f) qrow[a.map ? a.map[hi[j]] : hi[j]] = e / Z;
  }
  const float target = philox_u(sp.seed, (uint32_t)pos, PH_DRAFT) * Z;
  const float c0 = cum[tid], c1 = cum[tid + 1];
  if (c1 > c0) atomicMax(&last_pos, tid);
  if (target >= c0 && target < c1) own_a = tid;
  __syncthreads();
  const int own = own_a >= 0 ? own_a : last_pos;
  if (own < 0 && tid == 0) {  // M1 review: no thread owns the draw (Z 0 / NaN, overflowing logits): write a defined draft; its q row stays 0, so verify rejects it and samples from p (exact)
    s->draft[k] = a.map ? a.map[0] : 0;
    s->conf[k] = 1.f;
    s->n_prod = k + 1;
  }
  if (tid == own) {
    float acc = cum[own];
    int pick = -1, last = -1;
    for (int j = 2 * tid; j < 2 * tid + 2 && j < n; ++j) {
      const float e = expf(hv[j] - mx);
      if (e > 0.f) {
        last = j;
        acc += e;
        if (acc > target) {
          pick = j;
          break;
        }
      }
    }
    if (pick < 0) pick = last;
    const int p = hi[pick];
    s->draft[k] = a.map ? a.map[p] : p;
    s->conf[k] = 1.0f / Z;
    s->n_prod = k + 1;
  }
}

// ---- seam: the production M1 kernels on synthetic rows (small V). One graph per trial; the trial index lives on the device (position = 16 * trial + s).
struct M1Trial {
  int V, nd, K, L;
  const bf16* plog;
  const bf16* qlog;
  const int32_t* map;
  const SampDev* sp;
  SpecDev* sdev;
  int32_t *vtok, *am_tok;
  float *scr, *scrq, *q, *pacc;
  int32_t *res, *full;
  const int32_t* counts;
  const uint32_t* pbits;
  unsigned long long *h1, *h2, *hc, *ctr;
  int32_t* rec;  // [2][10]: n_acc, emitted tokens of the two cycles
};

__global__ void m1_begin_kernel(SpecDev* s, const unsigned long long* ctr, int which) {
  if (threadIdx.x != 0) return;
  s->pos = (int)(ctr[0] * 16ull) + which;
  s->act = 1;
  s->n_prod = 0;
  s->gen = 1;
  s->max_new = 1 << 30;
  s->n_stop = 0;
  s->force_c = 0;
}
__global__ void m1_vtok_kernel(const SpecDev* s, int32_t* vtok, int K) {
  if (threadIdx.x != 0) return;
  vtok[0] = 0;
  for (int r = 0; r < K; ++r) vtok[r + 1] = s->draft[r];
}
__global__ void m1_collect_kernel(const SpecDev* s, const int32_t* tok_out, int32_t* rec, int which) {
  if (threadIdx.x != 0) return;
  rec[which * 10] = s->n_acc;
  for (int i = 0; i < 9; ++i) rec[which * 10 + 1 + i] = tok_out[i];
}
__global__ void m1_final_kernel(const int32_t* rec, int V, unsigned long long* h1, unsigned long long* h2, unsigned long long* hc, unsigned long long* ctr) {
  if (threadIdx.x != 0) return;
  const int t0 = rec[1];
  const int t1 = rec[0] >= 1 ? rec[2] : rec[11];  // the second token: from the first cycle when it accepted a draft, else the first token of the cycle at s = 1
  atomicAdd(&h1[t0], 1ull);
  atomicAdd(&h2[(size_t)t0 * V + t1], 1ull);
  atomicAdd(&hc[rec[0]], 1ull);
  ctr[0] += 1ull;
}

void m1_enqueue_trial(const M1Trial& m, cudaStream_t st) {
  const int T = m.K + 1;
  for (int which = 0; which < 2; ++which) {
    m1_begin_kernel<<<1, 32, 0, st>>>(m.sdev, m.ctr, which);
    for (int r = 0; r < m.K; ++r) {
      DraftSampArgs d{};
      d.s = m.sdev;
      d.logits = m.qlog + (size_t)(which + r) * m.nd;
      d.mode = r == 0 ? 0 : 1;
      d.nv = m.nd;
      d.map = m.map;
      d.sp = m.sp;
      d.counts = m.counts;
      d.pbits = m.pbits;
      d.scr = m.scrq;
      d.q = m.q;
      d.qstride = m.V;
      d.pos_fixed = -1;
      draft_sample_kernel<<<1, 1024, 0, st>>>(d);
    }
    m1_vtok_kernel<<<1, 32, 0, st>>>(m.sdev, m.vtok, m.K);
    SampArgs sa{};
    sa.logits = m.plog + (size_t)which * m.V;
    sa.V = m.V;
    sa.sp = m.sp;
    sa.counts = m.counts;
    sa.pbits = m.pbits;
    sa.vtok = m.vtok;
    sa.T = T;
    sa.dev_ctr = m.sdev;
    sa.pos_fixed = -1;
    sa.scr = m.scr;
    sa.pacc = m.pacc;
    sa.res = m.res;
    sa.full = m.full;
    sa.q = m.q;
    sa.qstride = m.V;
    launch_sample_rows(sa, st);
    spec_accept_samp_kernel<<<1, 32, 0, st>>>(m.sdev, m.vtok, m.am_tok, T, m.sp, nullptr, m.pacc, m.res, m.full);
    m1_collect_kernel<<<1, 32, 0, st>>>(m.sdev, m.am_tok, m.rec, which);
  }
  m1_final_kernel<<<1, 32, 0, st>>>(m.rec, m.V, m.h1, m.h2, m.hc, m.ctr);
}
}  // namespace

void sample_rows_release(const float* scr) {
  std::lock_guard<std::mutex> lk(g_ks_mu);
  for (auto& p : g_ks_lanes)
    if (p == scr) p = nullptr;
}
void sample_rows_counts(unsigned long long* chain, unsigned long long* fallback) {
  *chain = g_ks_used.load();
  *fallback = g_ks_fallback.load();
}

void sample_rows(const SampArgs& a, cudaStream_t st) {
  launch_sample_rows(a, st);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("sample_rows: ") + cudaGetErrorString(e));
}

void draft_sample(const DraftSampArgs& a, cudaStream_t st) {
  launch_pdl(draft_sample_kernel, dim3(1), dim3(1024), 0, st, a);  // q at the request's own sampling parameters (qscale stays 1; the DGXI_SPEC_QT experiment was removed in review)
}

namespace {
std::atomic<int> g_q_draft{-1};
}
bool q_draft_default() {
  int v = g_q_draft.load();
  if (v < 0) {
    const char* e = std::getenv("DGXI_SPEC_Q");
    v = (e && e[0] == '1') ? 1 : 0;  // M1 ships off: no measured speed gain (M1.3); DGXI_SPEC_Q=1 turns it on
    g_q_draft.store(v);
  }
  return v != 0;
}
void set_q_draft_default(bool on) { g_q_draft.store(on ? 1 : 0); }

void m1_test(const bf16* plog, const bf16* qlog, int L, int V, int nd, const int32_t* map, int K, int n_trials, const SampDev& sp, unsigned long long* h1,
             unsigned long long* h2, unsigned long long* hc) {
  if (K < 1 || K > 7 || L < K + 2 || nd < 1 || nd > V || V > 4096) throw std::runtime_error("m1_test: bad shape");
  std::vector<void*> bufs;
  struct Free {
    std::vector<void*>& b;
    ~Free() {
      cudaDeviceSynchronize();
      for (void* p : b) cudaFree(p);
    }
  } fr{bufs};
  struct Rel {  // destroyed before `fr`: the lanes' scr buffers are freed next, so give their K2 workspace lanes back
    std::vector<const float*> v;
    ~Rel() {
      cudaDeviceSynchronize();
      for (const float* p : v) sample_rows_release(p);
    }
  } rel;
  auto take = [&](size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("m1_test: cudaMalloc");
    bufs.push_back(p);
    cudaMemset(p, 0, n);
    return p;
  };
  auto up = [&](const void* h, size_t n) {
    void* p = take(n);
    cudaMemcpy(p, h, n, cudaMemcpyHostToDevice);
    return p;
  };
  M1Trial base{};
  base.V = V;
  base.nd = nd;
  base.K = K;
  base.L = L;
  base.plog = static_cast<const bf16*>(up(plog, (size_t)L * V * 2));
  base.qlog = static_cast<const bf16*>(up(qlog, (size_t)L * nd * 2));
  base.map = map ? static_cast<const int32_t*>(up(map, (size_t)nd * 4)) : nullptr;
  base.sp = static_cast<const SampDev*>(up(&sp, sizeof sp));
  base.counts = static_cast<const int32_t*>(take((size_t)V * 4));
  base.pbits = static_cast<const uint32_t*>(take((size_t)(V / 32 + 2) * 4));
  base.h1 = reinterpret_cast<unsigned long long*>(take((size_t)V * 8));
  base.h2 = reinterpret_cast<unsigned long long*>(take((size_t)V * V * 8));
  base.hc = reinterpret_cast<unsigned long long*>(take(16 * 8));
  // independent lanes (own streams and scratch) run disjoint ranges of the trial index: position = 16 * trial + s
  constexpr int LANES = 8;
  const int per = (n_trials + LANES - 1) / LANES;
  std::vector<M1Trial> lane(LANES, base);
  std::vector<cudaStream_t> st(LANES);
  std::vector<cudaGraphExec_t> ge(LANES);
  for (int i = 0; i < LANES; ++i) {
    M1Trial& m = lane[i];
    m.sdev = static_cast<SpecDev*>(take(sizeof(SpecDev)));
    m.vtok = static_cast<int32_t*>(take(16 * 4));
    m.am_tok = static_cast<int32_t*>(take(16 * 4));
    m.scr = static_cast<float*>(take((size_t)8 * V * 4));
    rel.v.push_back(m.scr);
    m.scrq = static_cast<float*>(take((size_t)std::max(nd, 1) * 4));
    m.q = static_cast<float*>(take((size_t)8 * V * 4));
    m.pacc = static_cast<float*>(take(64 * 4));
    m.res = reinterpret_cast<int32_t*>(m.pacc) + 8;
    m.full = reinterpret_cast<int32_t*>(m.pacc) + 16;
    m.ctr = reinterpret_cast<unsigned long long*>(take(8));
    const unsigned long long c0 = (unsigned long long)i * (unsigned long long)per;
    cudaMemcpy(m.ctr, &c0, 8, cudaMemcpyHostToDevice);
    m.rec = static_cast<int32_t*>(take(20 * 4));
    cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking);
    cudaGraph_t g;
    cudaStreamBeginCapture(st[i], cudaStreamCaptureModeThreadLocal);
    m1_enqueue_trial(m, st[i]);
    cudaStreamEndCapture(st[i], &g);
    const cudaError_t ie = cudaGraphInstantiate(&ge[i], g, 0);
    cudaGraphDestroy(g);
    if (ie != cudaSuccess) throw std::runtime_error(std::string("m1_test: graph: ") + cudaGetErrorString(ie));
  }
  for (int t = 0; t < per; ++t)
    for (int i = 0; i < LANES; ++i) cudaGraphLaunch(ge[i], st[i]);
  cudaDeviceSynchronize();
  const cudaError_t e = cudaGetLastError();
  for (int i = 0; i < LANES; ++i) {
    cudaGraphExecDestroy(ge[i]);
    cudaStreamDestroy(st[i]);
  }
  if (e != cudaSuccess) throw std::runtime_error(std::string("m1_test: ") + cudaGetErrorString(e));
  const M1Trial& m = base;
  cudaMemcpy(h1, m.h1, (size_t)V * 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(h2, m.h2, (size_t)V * V * 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(hc, m.hc, 16 * 8, cudaMemcpyDeviceToHost);
}

void sample_fast_stats(unsigned long long out[8], bool reset) {
  cudaDeviceSynchronize();
  if (cudaMemcpyFromSymbol(out, g_samp_stats, 8 * sizeof(unsigned long long)) != cudaSuccess) throw std::runtime_error("sample_fast_stats: copy failed");
  if (reset) {
    unsigned long long z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (cudaMemcpyToSymbol(g_samp_stats, z, sizeof(z)) != cudaSuccess) throw std::runtime_error("sample_fast_stats: reset failed");
  }
}

void spec_accept_samp(SpecDev* s, const int32_t* vtok, int32_t* tok_out, int T, const SampDev* sp, int32_t* counts, const float* pacc, const int32_t* res,
                      const int32_t* full, cudaStream_t st) {
  launch_pdl(spec_accept_samp_kernel, dim3(1), dim3(32), 0, st, s, vtok, tok_out, T, sp, counts, pacc, res, full);
}

void samp_count(const int32_t* full, int32_t* counts, cudaStream_t st) { samp_count_kernel<<<1, 32, 0, st>>>(full, counts); }

void pld_mtp_test(const float* p, const float* q, const int32_t* dM, const int32_t* dP, const int32_t* mP, const int32_t* nM, int V, int L, int rule, int n_trials, uint64_t seed,
                  unsigned long long* h1, unsigned long long* h2, unsigned long long* h23, unsigned long long* hfirst, unsigned long long* hsrc, cudaStream_t st) {
  if (V > 64 || L < 10) throw std::runtime_error("pld_mtp_test: V <= 64, L >= 10");
  pld_mtp_test_kernel<<<(n_trials + 127) / 128, 128, 0, st>>>(p, q, dM, dP, mP, nM, V, L, rule, n_trials, seed, h1, h2, h23, hfirst, hsrc);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("pld_mtp_test: ") + cudaGetErrorString(e));
}

void spec_accept_test(const float* p, const int32_t* d, int V, int K, int n_trials, uint64_t seed, unsigned long long* h1, unsigned long long* h2,
                      unsigned long long* hc, cudaStream_t st) {
  spec_accept_test_kernel<<<(n_trials + 127) / 128, 128, 0, st>>>(p, d, V, K, n_trials, seed, h1, h2, hc);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("spec_accept_test: ") + cudaGetErrorString(e));
}

}  // namespace q4m
