// q4m sequence-mixer reference ops: GDN (32 value heads, 2 per key head) and QSA attention with the compressed-key indexer and
// the scaled FP8 KV path.
#include <cfloat>

#include "engine_q4m/dequant.cuh"
#include "engine_q4m/kv_fp8.cuh"
#include "engine_q4m/ops.hpp"
#include "loader/common.hpp"

namespace q4m {
namespace {
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }
inline unsigned blocks(long n, int t) { return (unsigned)((n + t - 1) / t); }

// ------------------------------------------------------------------------------------------------------------- GDN
// depthwise causal conv k=4 over [hist(3); qkv]: each bf16*bf16 product rounded to bf16, fp32 accumulation, silu, bf16
__global__ void gdn_conv_kernel(const bf16* qkv, const bf16* hist, const bf16* w, int T, bf16* out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= GDN_C) return;
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = t + k;
    const bf16 v = idx < 3 ? hist[(size_t)idx * GDN_C + c] : qkv[(size_t)(idx - 3) * GDN_C + c];
    acc += bf16r(__fmul_rn(b2f(v), b2f(w[(size_t)c * 4 + k])));
  }
  out[(size_t)t * GDN_C + c] = f2b(siluf_(acc));
}
__global__ void gdn_hist_kernel(const bf16* qkv, const bf16* hist, int T, bf16* nh) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= GDN_C) return;
  for (int i = 0; i < 3; ++i) {
    const int j = T + i;
    nh[(size_t)i * GDN_C + c] = j < 3 ? hist[(size_t)j * GDN_C + c] : qkv[(size_t)(j - 3) * GDN_C + c];
  }
}

// One block per value head (32 blocks), thread j owns value column j and keeps the 128 state entries S[k][j] in registers.
// Per step: S *= exp(g); kv = S^T k; delta = (v - kv) * beta; S += k (x) delta; out = S^T q. fp32, sequential in k.
__global__ void __launch_bounds__(128)
    gdn_rec_kernel(const bf16* conv, const bf16* a, const bf16* b, const float* A_log, const float* dt_bias, float* state, int T, bf16* core) {
  __shared__ float red[32];
  __shared__ float qs[128], ks[128];
  const int h = blockIdx.x, kh = h >> 1, j = threadIdx.x;
  float St[128];
#pragma unroll
  for (int k = 0; k < 128; ++k) St[k] = state[((size_t)h * 128 + k) * 128 + j];
  const float negA = -expf(A_log[h]);
  const float dtb = dt_bias[h];
  for (int t = 0; t < T; ++t) {
    const bf16* row = conv + (size_t)t * GDN_C;
    const float qr = b2f(row[kh * 128 + j]), kr = b2f(row[2048 + kh * 128 + j]), vr = b2f(row[4096 + h * 128 + j]);
    const float sq = block_sum<128>(qr * qr, red);
    const float sk = block_sum<128>(kr * kr, red);
    qs[j] = __fmul_rn(__fmul_rn(qr, rsqrtf(sq + 1e-6f)), 0.08838834764831845f);
    ks[j] = __fmul_rn(kr, rsqrtf(sk + 1e-6f));
    __syncthreads();
    const float av = __fadd_rn(b2f(a[(size_t)t * GDN_NV + h]), dtb);
    const float sp = av > 20.f ? av : log1pf(expf(av));
    const float g = __fmul_rn(negA, sp);
    const float beta = sigmoidf_(b2f(b[(size_t)t * GDN_NV + h]));
    const float eg = expf(g);
    float kv = 0.f;
#pragma unroll
    for (int k = 0; k < 128; ++k) {
      St[k] = __fmul_rn(St[k], eg);
      kv = __fadd_rn(kv, __fmul_rn(St[k], ks[k]));
    }
    const float delta = __fmul_rn(__fsub_rn(vr, kv), beta);
    float o = 0.f;
#pragma unroll
    for (int k = 0; k < 128; ++k) {
      St[k] = __fadd_rn(St[k], __fmul_rn(ks[k], delta));
      o = __fadd_rn(o, __fmul_rn(St[k], qs[k]));
    }
    core[((size_t)t * GDN_NV + h) * 128 + j] = f2b(o);
    __syncthreads();
  }
#pragma unroll
  for (int k = 0; k < 128; ++k) state[((size_t)h * 128 + k) * 128 + j] = St[k];
}

// y = bf16(((x * rsqrt(mean(x^2)+eps)) * w) * sigmoid(z)), per (token, value head)
__global__ void __launch_bounds__(128) gdn_gate_norm_kernel(const bf16* core, const bf16* z, const bf16* nw, float eps, bf16* y) {
  __shared__ float red[32];
  const size_t row = blockIdx.x;  // t * 32 + h
  const int j = threadIdx.x;
  const float x = b2f(core[row * 128 + j]);
  const float ss = block_sum<128>(x * x, red);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.f), eps));
  float v = __fmul_rn(__fmul_rn(x, r), b2f(nw[j]));
  v = __fmul_rn(v, sigmoidf_(b2f(z[row * 128 + j])));
  y[row * 128 + j] = f2b(v);
}

// ------------------------------------------------------------------------------------------------------------- QSA
__global__ void split_gate_kernel(const bf16* qg, int T, bf16* gate) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)T * NQ * HD) return;
  const size_t th = i / HD;  // t*16 + h
  gate[i] = qg[th * 2 * HD + HD + (i % HD)];
}

__global__ void kv_store_kernel(const bf16* k, const bf16* v, const bf16* iq, int T, int pos0, bool fp8, float ks, float vs, void* kc, void* vc,
                                bf16* rawc) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t n = (size_t)T * NKV * HD;
  if (i < n) {
    const size_t t = i / (NKV * HD), c = i % (NKV * HD);
    const size_t dst = (size_t)(pos0 + t) * NKV * HD + c;
    if (fp8) {
      static_cast<uint8_t*>(kc)[dst] = kv_q_s(k[i], ks);
      static_cast<uint8_t*>(vc)[dst] = kv_q_s(v[i], vs);
    } else {
      static_cast<bf16*>(kc)[dst] = k[i];
      static_cast<bf16*>(vc)[dst] = v[i];
    }
  }
  if (i < (size_t)T * IDX_D) {
    const size_t t = i / IDX_D, c = i % IDX_D;
    rawc[(size_t)(pos0 + t) * IDX_D + c] = iq[t * ((IDX_H + 1) * IDX_D) + IDX_H * IDX_D + c];
  }
}

__global__ void idx_pool_kernel(const bf16* rawc, int nb, bf16* kb) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)nb * IDX_D) return;
  const size_t b = i / IDX_D, d = i % IDX_D;
  float s = 0.f;
#pragma unroll
  for (int g = 0; g < IDX_G; ++g) s += b2f(rawc[(b * IDX_G + g) * IDX_D + d]);
  kb[i] = f2b(__fdiv_rn(s, (float)IDX_G));
}

// score[t][b] = sum_h relu(<q[t][h], kb[b]>), -inf for groups not complete at the query position
__global__ void __launch_bounds__(128) idx_scores_kernel(const bf16* iqq, int pos0, const bf16* kb, int nb, float* sc) {
  __shared__ float q[IDX_H][IDX_D];
  const int t = blockIdx.x;
  for (int i = threadIdx.x; i < IDX_H * IDX_D; i += 128) q[i / IDX_D][i % IDX_D] = b2f(iqq[(size_t)t * IDX_H * IDX_D + i]);
  __syncthreads();
  const int b = blockIdx.y * 128 + threadIdx.x;
  if (b >= nb) return;
  const int complete = (pos0 + t + 1) / IDX_G;
  float out;
  if (b >= complete) {
    out = -INFINITY;
  } else {
    out = 0.f;
    for (int h = 0; h < IDX_H; ++h) {
      float d = 0.f;
      for (int i = 0; i < IDX_D; ++i) d = fmaf(q[h][i], b2f(kb[(size_t)b * IDX_D + i]), d);
      out = __fadd_rn(out, fmaxf(d, 0.f));
    }
  }
  sc[(size_t)t * nb + b] = out;
}

__device__ __forceinline__ uint32_t fkey(float f) {
  uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Marks the selected compressed blocks per query: all complete blocks when there are at most 512, else the 512 highest scores
// (ties broken towards the lowest block id).
__global__ void __launch_bounds__(512) idx_select_kernel(const float* sc, int pos0, int nb, uint8_t* sel) {
  __shared__ float red[32];
  __shared__ int tie_pre[512];
  const int t = blockIdx.x, tid = threadIdx.x;
  const int complete = (pos0 + t + 1) / IDX_G;
  const int kk = nb < IDX_BUDGET_BLOCKS ? nb : IDX_BUDGET_BLOCKS;
  const float* s = sc + (size_t)t * nb;
  uint8_t* o = sel + (size_t)t * nb;
  if (complete <= kk) {
    for (int b = tid; b < nb; b += 512) o[b] = b < complete;
    return;
  }
  const int ch = (nb + 511) / 512;
  const int b0 = tid * ch, b1 = min(nb, b0 + ch);
  uint32_t res = 0;
  for (int bit = 31; bit >= 0; --bit) {
    const uint32_t cand = res | (1u << bit);
    int c = 0;
    for (int b = b0; b < b1; ++b) c += (b < complete && fkey(s[b]) >= cand);
    const float tot = block_sum<512>((float)c, red);
    if (tot >= (float)kk) res = cand;
  }
  int gt = 0, ties = 0;
  for (int b = b0; b < b1; ++b) {
    if (b >= complete) continue;
    const uint32_t k = fkey(s[b]);
    gt += k > res;
    ties += k == res;
  }
  const float tot_gt = block_sum<512>((float)gt, red);
  tie_pre[tid] = ties;
  __syncthreads();
  if (tid == 0) {
    int run = 0;
    for (int i = 0; i < 512; ++i) {
      int v = tie_pre[i];
      tie_pre[i] = run;
      run += v;
    }
  }
  __syncthreads();
  const int need = kk - (int)tot_gt;
  int rank = tie_pre[tid];
  for (int b = b0; b < b1; ++b) {
    uint8_t m = 0;
    if (b < complete) {
      const uint32_t k = fkey(s[b]);
      if (k > res) m = 1;
      else if (k == res) m = (rank++ < need);
    }
    o[b] = m;
  }
}

// scores[t][h][s] = <q[t][h], K[s][g]> * scale for allowed keys (causal and (selected block or open tail)), -inf elsewhere.
// FP8 mode: q is rounded to e4m3 (scale 1), K is the stored e4m3 (scale folded into `scale`).
__global__ void __launch_bounds__(256)
    attn_scores_kernel(const bf16* q, int pos0, const void* kc, const uint8_t* sel, int nb, int Tk, float scale, bool fp8, float* scores) {
  __shared__ float qf[8][HD];
  const int t = blockIdx.x, g = blockIdx.y;
  for (int i = threadIdx.x; i < 8 * HD; i += 256) {
    float v = b2f(q[((size_t)t * NQ + g * 8) * HD + i]);
    if (fp8) v = kv_dq(kv_q(f2b(v)));
    qf[i / HD][i % HD] = v;
  }
  __syncthreads();
  const int qpos = pos0 + t;
  const int complete = (qpos + 1) / IDX_G;
  for (int s = threadIdx.x; s < Tk; s += 256) {
    bool ok = s <= qpos && (s >= complete * IDX_G || ((s >> 2) < nb && sel[(size_t)t * nb + (s >> 2)]));
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.f;
    if (ok) {
      const size_t row = ((size_t)s * NKV + g) * HD;
      for (int d = 0; d < HD; ++d) {
        float kvv = fp8 ? kv_dq(static_cast<const uint8_t*>(kc)[row + d]) : b2f(static_cast<const bf16*>(kc)[row + d]);
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = fmaf(qf[r][d], kvv, acc[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) scores[((size_t)t * NQ + g * 8 + r) * Tk + s] = ok ? __fmul_rn(acc[r], scale) : -INFINITY;
  }
}

__global__ void __launch_bounds__(256) attn_softmax_kernel(float* sc, int Tk) {
  __shared__ float red[32];
  float* row = sc + (size_t)blockIdx.x * Tk;
  float m = -INFINITY;
  for (int i = threadIdx.x; i < Tk; i += 256) m = fmaxf(m, row[i]);
  m = block_max<256>(m, red);
  float sum = 0.f;
  for (int i = threadIdx.x; i < Tk; i += 256) {
    float e = expf(__fsub_rn(row[i], m));
    row[i] = e;
    sum += e;
  }
  sum = block_sum<256>(sum, red);
  for (int i = threadIdx.x; i < Tk; i += 256) row[i] = __fdiv_rn(row[i], sum);
}

// o[t][h][d] = bf16( bf16(sum_s p[s] V[s][g][d] * vs) * sigmoid(gate) )
__global__ void __launch_bounds__(256) attn_pv_kernel(const float* p, int Tk, const void* vc, bool fp8, float vs, const bf16* gate, bf16* o) {
  const size_t row = blockIdx.x;  // t*16 + h
  const int h = (int)(row % NQ), g = h / 8, d = threadIdx.x;
  const float* pr = p + row * Tk;
  float acc = 0.f;
  for (int s = 0; s < Tk; ++s) {
    const float pv = pr[s];
    if (pv == 0.f) continue;
    const size_t at = ((size_t)s * NKV + g) * HD + d;
    const float vv = fp8 ? kv_dq(static_cast<const uint8_t*>(vc)[at]) : b2f(static_cast<const bf16*>(vc)[at]);
    acc = fmaf(pv, vv, acc);
  }
  const float o1 = bf16r(__fmul_rn(acc, vs));
  o[row * HD + d] = f2b(__fmul_rn(o1, sigmoidf_(b2f(gate[row * HD + d]))));
}
}  // namespace

void gdn_conv(const bf16* qkv, const bf16* hist, const bf16* w, int T, bf16* out, bf16* new_hist) {
  gdn_conv_kernel<<<dim3(GDN_C / 256, T), 256>>>(qkv, hist, w, T, out);
  CUDA_CHECK(cudaGetLastError());
  gdn_hist_kernel<<<GDN_C / 256, 256>>>(qkv, hist, T, new_hist);
  CUDA_CHECK(cudaGetLastError());
}
void gdn_rec(const bf16* conv, const bf16* a, const bf16* b, const float* A_log, const float* dt_bias, float* state, int T, bf16* core) {
  gdn_rec_kernel<<<GDN_NV, 128>>>(conv, a, b, A_log, dt_bias, state, T, core);
  CUDA_CHECK(cudaGetLastError());
}
void gdn_gate_norm(const bf16* core, const bf16* z, const bf16* nw, int T, float eps, bf16* y) {
  gdn_gate_norm_kernel<<<(unsigned)((size_t)T * GDN_NV), 128>>>(core, z, nw, eps, y);
  CUDA_CHECK(cudaGetLastError());
}
void split_gate(const bf16* qg, int T, bf16* gate) {
  split_gate_kernel<<<blocks((long)T * NQ * HD, 256), 256>>>(qg, T, gate);
  CUDA_CHECK(cudaGetLastError());
}
void kv_store(const bf16* k, const bf16* v, const bf16* iq, int T, int pos0, bool fp8, float ks, float vs, void* kc, void* vc, bf16* rawc) {
  kv_store_kernel<<<blocks((long)T * NKV * HD, 256), 256>>>(k, v, iq, T, pos0, fp8, ks, vs, kc, vc, rawc);
  CUDA_CHECK(cudaGetLastError());
}
void idx_pool(const bf16* rawc, int nb, bf16* kb) {
  if (nb == 0) return;
  idx_pool_kernel<<<blocks((long)nb * IDX_D, 256), 256>>>(rawc, nb, kb);
  CUDA_CHECK(cudaGetLastError());
}
void idx_scores(const bf16* iqq, int tq, int pos0, const bf16* kb, int nb, float* sc) {
  if (nb == 0) return;
  idx_scores_kernel<<<dim3(tq, (nb + 127) / 128), 128>>>(iqq, pos0, kb, nb, sc);
  CUDA_CHECK(cudaGetLastError());
}
void idx_select(const float* sc, int tq, int pos0, int nb, uint8_t* sel) {
  if (nb == 0) return;
  idx_select_kernel<<<tq, 512>>>(sc, pos0, nb, sel);
  CUDA_CHECK(cudaGetLastError());
}
void attn_scores(const bf16* q, int tq, int pos0, const void* kc, const uint8_t* sel, int nb, int Tk, float scale, bool fp8, float* scores) {
  attn_scores_kernel<<<dim3(tq, NQ / 8), 256>>>(q, pos0, kc, sel, nb, Tk, scale, fp8, scores);
  CUDA_CHECK(cudaGetLastError());
}
void attn_softmax(float* scores, int rows, int Tk) {
  attn_softmax_kernel<<<rows, 256>>>(scores, Tk);
  CUDA_CHECK(cudaGetLastError());
}
void attn_pv(const float* p, int tq, int Tk, const void* vc, bool fp8, float vs, const bf16* gate, bf16* o) {
  attn_pv_kernel<<<(unsigned)((size_t)tq * NQ), 256>>>(p, Tk, vc, fp8, vs, gate, o);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace q4m
