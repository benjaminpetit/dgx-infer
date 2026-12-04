// Fast-prefill GDN pieces. 5c: gated_rmsnorm_mx; 5e: gdn_chunk, the chunked (WY / UT form) gated
// delta rule on tensor cores.
#include <stdexcept>

#include "engine_q4m/mma_sm121.cuh"
#include "engine_q4m/pf_q4m_ops.hpp"
#include "engine_q4m/quant.cuh"
#include "loader/common.hpp"

namespace q4m {
using namespace mma;

namespace {
constexpr int NV = 32, DV = 128;

// One block (128 threads = 4 warps) per (t, head): the arithmetic of Q2 gdn_gate_norm_kernel followed by the MXFP8 quantisation of
// the bf16-rounded result, warp w taking d in [32w, 32w+32): oq[t][h*128+d], os[t][4h+w].
__global__ void __launch_bounds__(128) gated_rmsnorm_mx_kernel(const bf16* o, const bf16* z, int ldz, const bf16* w, float eps,
                                                               bf16* out, uint8_t* oq, uint8_t* os, int ldos) {
  __shared__ float red[32];
  const int t = blockIdx.x / NV, h = blockIdx.x % NV, d = threadIdx.x;
  const size_t oi = (size_t)t * (NV * DV) + h * DV + d;
  const float x = ldbf(o + oi);
  const float ss = block_sum<128>(x * x, red);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float)DV), eps));
  float v = __fmul_rn(__fmul_rn(x, r), ldbf(w + d));
  v = __fmul_rn(v, sigmoidf_(ldbf(z + (size_t)t * ldz + h * DV + d)));
  const bf16 ob = __float2bfloat16_rn(v);
  if (out) out[oi] = ob;
  uint8_t q, sb;
  mxfp8_quant_lane(__bfloat162float(ob), q, sb);
  oq[oi] = q;
  if ((d & 31) == 0) os[(size_t)t * ldos + h * 4 + (d >> 5)] = sb;
}

// depthwise causal conv k = 4 over [hist(3); qkv] (Q2 gdn_conv_kernel): each bf16 x bf16 product rounded to bf16, fp32 accumulation
__global__ void gdn_conv_kernel(const bf16* qkv, int ldq, const bf16* hist, const bf16* w, int T, bf16* out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int idx = t + k;
    const bf16 v = idx < 3 ? hist[(size_t)idx * 8192 + c] : qkv[(size_t)(idx - 3) * ldq + c];
    acc += bf16r(__fmul_rn(__bfloat162float(v), __bfloat162float(w[(size_t)c * 4 + k])));
  }
  out[(size_t)t * 8192 + c] = __float2bfloat16_rn(siluf_(acc));
}
__global__ void gdn_hist_kernel(const bf16* qkv, int ldq, bf16* hist, int T) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  bf16 nw[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int j = T + i;
    nw[i] = j < 3 ? hist[(size_t)j * 8192 + c] : qkv[(size_t)(j - 3) * ldq + c];
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) hist[(size_t)i * 8192 + c] = nw[i];
}
// units: 0..15 q heads, 16..31 k heads (contiguous 128-channel slices of the conv output), 32..63 per-v-head beta / log decay
__global__ void gdn_prep_kernel(const bf16* conv, const bf16* ba, const float* A_log, const float* dt_bias, int T, bf16* ql, bf16* kl,
                                float* glog, float* beta) {
  __shared__ float red[32];
  const int t = blockIdx.y, u = blockIdx.x;
  if (u < 32) {
    const float v = ldbf(conv + (size_t)t * 8192 + u * 128 + threadIdx.x);
    const float ss = block_sum<128>(v * v, red);
    const float r = rsqrtf(ss + 1e-6f);
    (u < 16 ? ql : kl)[(size_t)t * 2048 + (u & 15) * 128 + threadIdx.x] = __float2bfloat16_rn(v * r);
  } else if (threadIdx.x == 0) {
    const int h = u - 32;
    const float b = ldbf(ba + (size_t)t * 64 + h), a = ldbf(ba + (size_t)t * 64 + 32 + h);
    beta[(size_t)t * 32 + h] = sigmoidf_(b);
    const float x = __fadd_rn(a, dt_bias[h]);
    const float sp = x > 20.f ? x : log1pf(expf(x));
    glog[(size_t)t * 32 + h] = __fmul_rn(-expf(A_log[h]), sp);
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// gdn_chunk_kernel: one block (256 threads = 8 warps) per v-head h (kh = h / 3). Sequential over sub-chunks of 64 rows.
//
// Per sub-chunk (G_i = inclusive fp32 cumsum of the log decay, eG_i = exp(G_i), A strictly lower, T = (I - A)^-1):
//   A[i][j]  = -beta_i (k_i . k_j) exp(G_i - G_j)                                  (j < i)
//   rhs_i    = beta_i (v_i - eG_i (S k_i))            u = T rhs
//   o_i      = qscale eG_i (S q_i) + sum_{j<=i} qscale (q_i . k_j) exp(G_i - G_j) u_j
//   S       <- eG_63 S + sum_i exp(G_63 - G_i) u_i k_i^T
// (S[v][kd] as in gdn_recurrence). The S-dependent products are computed transposed (M = v, 16 per warp: warp w owns
// v in [16w, 16w+16), S lives in registers as 16 m16n8 accumulator tiles), so every A operand (S, rhs^T, u^T) comes
// straight from accumulator registers and the B operands (K, Q, T, Tm2 rows) are row-major smem for ldmatrix.
// q / k are bf16-exact; fp32 operands (S, rhs, u, T, Tm2) are split x = hi + lo (two bf16): PREC = 1 does hi*B + lo*B
// (B exact) or hh + hl + lh (both split), PREC = 0 a single bf16 pass.
// ---------------------------------------------------------------------------------------------------------------------
constexpr int GC_SMEM = 98560 + 4 * 256;

__device__ __forceinline__ uint32_t pk2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
  hi = pk2(x0, x1);
  lo = pk2(x0 - bf16r(x0), x1 - bf16r(x1));
}
__device__ __forceinline__ void named_bar192() { asm volatile("bar.sync 2, 192;\n" ::: "memory"); }

// A fragments (hi, lo) of k16 step kk from the accumulator tiles 2kk / 2kk+1.
__device__ __forceinline__ void acc_to_a(const float (*c)[4], int kk, uint32_t ah[4], uint32_t al[4]) {
  split2(c[2 * kk][0], c[2 * kk][1], ah[0], al[0]);
  split2(c[2 * kk][2], c[2 * kk][3], ah[1], al[1]);
  split2(c[2 * kk + 1][0], c[2 * kk + 1][1], ah[2], al[2]);
  split2(c[2 * kk + 1][2], c[2 * kk + 1][3], ah[3], al[3]);
}

template <int PREC>
__global__ void __launch_bounds__(256, 1)
    gdn_chunk_kernel(const bf16* __restrict__ ql, const bf16* __restrict__ kl, const bf16* __restrict__ conv,
                     const float* __restrict__ glog, const float* __restrict__ beta, float* __restrict__ S_g, int T,
                     bf16* __restrict__ core) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint4* Kb[2] = {reinterpret_cast<uint4*>(smem_raw), reinterpret_cast<uint4*>(smem_raw + 16384)};
  uint4* Qb = reinterpret_cast<uint4*>(smem_raw + 32768);
  uint4* Vb = reinterpret_cast<uint4*>(smem_raw + 49152);
  uint4* Th = reinterpret_cast<uint4*>(smem_raw + 65536);
  uint4* Tl = reinterpret_cast<uint4*>(smem_raw + 73728);
  float* W = reinterpret_cast<float*>(smem_raw + 81920);  // [64][65] fp32, later the Tm2 hi / lo planes
  uint4* Mh = reinterpret_cast<uint4*>(smem_raw + 81920);
  uint4* Ml = reinterpret_cast<uint4*>(smem_raw + 81920 + 8192);
  float* Gs = reinterpret_cast<float*>(smem_raw + 98560);  // G[64]
  float* eG = Gs + 64;
  float* eGL = Gs + 128;
  float* bt = Gs + 192;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3, sub = lane >> 3;
  const int h = blockIdx.x, kh = h / 2;
  const int nsc = (T + 63) >> 6;
  const float qscale = 1.0f / sqrtf(128.f);

  auto load_rows = [&](uint4* dst, const bf16* src, int ld, int base, int n) {
    for (int c = tid; c < 64 * 16; c += 256) {
      const int r = c >> 4, ch = c & 15;
      const bool ok = r < n;
      cp_async16_zfill(&dst[r * 16 + (ch ^ (r & 7))], src + (size_t)(base + (ok ? r : 0)) * ld + ch * 8, ok ? 16 : 0);
    }
  };
  const bf16* kbase = kl + kh * 128;
  const bf16* qbase = ql + kh * 128;
  const bf16* vbase = conv + 4096 + h * 128;

  float s[16][4];
  {
    const float* Sg = S_g + (size_t)h * 16384;  // Q2 layout [k][v]
#pragma unroll
    for (int jt = 0; jt < 16; ++jt) {
      const int k0 = 8 * jt + 2 * qd, v0 = 16 * warp + g;
      s[jt][0] = Sg[(size_t)k0 * 128 + v0];
      s[jt][1] = Sg[(size_t)(k0 + 1) * 128 + v0];
      s[jt][2] = Sg[(size_t)k0 * 128 + v0 + 8];
      s[jt][3] = Sg[(size_t)(k0 + 1) * 128 + v0 + 8];
    }
  }
  load_rows(Kb[0], kbase, 2048, 0, min(64, T));
  load_rows(Qb, qbase, 2048, 0, min(64, T));
  load_rows(Vb, vbase, 8192, 0, min(64, T));
  cp_async_commit();
  // warp 0 owns the per-row decay / beta prefetch: lane handles rows lane and 32 + lane
  float gl0 = 0.f, gl1 = 0.f, bq0 = 0.f, bq1 = 0.f;
  if (warp == 0) {
    if (lane < T) {
      gl0 = glog[(size_t)lane * 32 + h];
      bq0 = beta[(size_t)lane * 32 + h];
    }
    if (32 + lane < T) {
      gl1 = glog[(size_t)(32 + lane) * 32 + h];
      bq1 = beta[(size_t)(32 + lane) * 32 + h];
    }
  }

  for (int n = 0; n < nsc; ++n) {
    const int cur = n & 1, base = 64 * n, nr = min(64, T - base);
    cp_async_wait<0>();
    __syncthreads();  // (1)
    if (n + 1 < nsc) load_rows(Kb[cur ^ 1], kbase, 2048, base + 64, min(64, T - base - 64));
    cp_async_commit();

    // ---- Gram K K^T (lower part), accumulators only
    const int mt = warp & 3, np = warp >> 2;
    float ga[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ga[i][0] = ga[i][1] = ga[i][2] = ga[i][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t a[4];
      ldmatrix_x4(a, &Kb[cur][(16 * mt + (lane & 15)) * 16 + ((2 * ks + (lane >> 4)) ^ (lane & 7))]);
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        if (2 * np + pp <= mt) {
          uint32_t b[4];
          ldmatrix_x4(b, &Kb[cur][(8 * (2 * (2 * np + pp) + (sub >> 1)) + (lane & 7)) * 16 +
                                  ((2 * ks + (sub & 1)) ^ (lane & 7))]);
          mma_bf16_16816(ga[2 * pp], a, b);
          mma_bf16_16816(ga[2 * pp + 1], a, b + 2);
        }
      }
    }
    // ---- cumulative decay (warp 0)
    if (warp == 0) {
      float x0 = gl0, x1 = gl1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y0 = __shfl_up_sync(0xffffffffu, x0, o), y1 = __shfl_up_sync(0xffffffffu, x1, o);
        if (lane >= o) {
          x0 += y0;
          x1 += y1;
        }
      }
      const float tot0 = __shfl_sync(0xffffffffu, x0, 31);
      const float G0 = x0, G1 = tot0 + x1;
      const float G63 = __shfl_sync(0xffffffffu, G1, 31);
      Gs[lane] = G0;
      Gs[32 + lane] = G1;
      eG[lane] = expf(G0);
      eG[32 + lane] = expf(G1);
      eGL[lane] = expf(G63 - G0);
      eGL[32 + lane] = expf(G63 - G1);
      bt[lane] = bq0;
      bt[32 + lane] = bq1;
      // prefetch the next sub-chunk's decay / beta
      const int nb0 = base + 64 + lane, nb1 = base + 96 + lane;
      gl0 = nb0 < T ? glog[(size_t)nb0 * 32 + h] : 0.f;
      bq0 = nb0 < T ? beta[(size_t)nb0 * 32 + h] : 0.f;
      gl1 = nb1 < T ? glog[(size_t)nb1 * 32 + h] : 0.f;
      bq1 = nb1 < T ? beta[(size_t)nb1 * 32 + h] : 0.f;
    }
    __syncthreads();  // (2)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int nt = 4 * np + e;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int i = 16 * mt + g + 8 * (c >> 1), j = 8 * nt + 2 * qd + (c & 1);
        float v = 0.f;
        if (j < i) v = -bt[i] * ga[e][c] * expf(Gs[i] - Gs[j]);
        W[i * 65 + j] = v;
      }
    }
    __syncthreads();  // (3)

    // ---- T = (I - A)^-1 (blocked forward substitution on 16 x 16 blocks) overlapped with P1 = S K^T, qS = S Q^T:
    // warps 0, 1: (1) the four diagonal blocks (I - A_ii)^-1 in registers (a 16-lane group per block, column c of T in
    // lane c, A[i][m] broadcast by shuffle); warps 2..7 meanwhile run the S products; (2) after a barrier warps 2..7
    // compute T_ij = T_ii (sum_{m=j}^{i-1} A_im T_mj) for block rows i = 1..3 (fp32 FMAs, fixed order) while
    // warps 0, 1 run their S products.
    float p1[8][4], qs_[8][4];
    auto p1qs = [&]() {
  #pragma unroll
      for (int i = 0; i < 8; ++i) {
        p1[i][0] = p1[i][1] = p1[i][2] = p1[i][3] = 0.f;
        qs_[i][0] = qs_[i][1] = qs_[i][2] = qs_[i][3] = 0.f;
      }
      for (int kk = 0; kk < 8; ++kk) {
        uint32_t ah[4], al[4];
        acc_to_a(s, kk, ah, al);
  #pragma unroll
        for (int pn = 0; pn < 4; ++pn) {
          uint32_t bk[4], bq[4];
          const int off = (8 * (2 * pn + (sub >> 1)) + (lane & 7)) * 16 + ((2 * kk + (sub & 1)) ^ (lane & 7));
          ldmatrix_x4(bk, &Kb[cur][off]);
          ldmatrix_x4(bq, &Qb[off]);
          mma_bf16_16816(p1[2 * pn], ah, bk);
          mma_bf16_16816(p1[2 * pn + 1], ah, bk + 2);
          mma_bf16_16816(qs_[2 * pn], ah, bq);
          mma_bf16_16816(qs_[2 * pn + 1], ah, bq + 2);
          if (PREC) {
            mma_bf16_16816(p1[2 * pn], al, bk);
            mma_bf16_16816(p1[2 * pn + 1], al, bk + 2);
            mma_bf16_16816(qs_[2 * pn], al, bq);
            mma_bf16_16816(qs_[2 * pn + 1], al, bq + 2);
          }
        }
      }
    };
    if (warp < 2) {
      const int rb = 16 * (tid >> 4), c = tid & 15;
      float tcol[16];
#pragma unroll
      for (int m = 0; m < 16; ++m) tcol[m] = 0.f;
#pragma unroll
      for (int i = 1; i < 16; ++i) {
        const float a = W[(rb + i) * 65 + rb + c];
        float acc = a;
#pragma unroll
        for (int m = 1; m < i; ++m) {
          const float am = __shfl_sync(0xffffffffu, a, m, 16);
          if (m > c) acc = fmaf(am, tcol[m], acc);
        }
        tcol[i] = c < i ? acc : 0.f;
      }
#pragma unroll
      for (int i = 1; i < 16; ++i)
        if (c < i) W[(rb + i) * 65 + rb + c] = tcol[i];
      W[(rb + c) * 65 + rb + c] = 1.f;  // unit diagonal: the diagonal blocks are now full T_ii
    } else {
      p1qs();
    }
    __syncthreads();  // (3b)
    if (warp >= 2) {
      const int t2 = tid - 64;
      float* Ysc = reinterpret_cast<float*>(Th);  // [3][16][16] scratch (the T planes are written later)
      for (int i = 1; i < 4; ++i) {
        for (int j = 0; j < i; ++j)
          for (int e = t2; e < 256; e += 192) {
            const int r = e >> 4, c = e & 15;
            float acc = 0.f;
            for (int m = j; m < i; ++m) {
              const float* ar = W + (16 * i + r) * 65 + 16 * m;
              const float* tc = W + (16 * m) * 65 + 16 * j + c;
#pragma unroll
              for (int q = 0; q < 16; ++q) acc = fmaf(ar[q], tc[q * 65], acc);
            }
            Ysc[(j * 16 + r) * 16 + c] = acc;
          }
        named_bar192();
        for (int j = 0; j < i; ++j)
          for (int e = t2; e < 256; e += 192) {
            const int r = e >> 4, c = e & 15;
            float acc = 0.f;
            for (int q = 0; q <= r; ++q) acc = fmaf(W[(16 * i + r) * 65 + 16 * i + q], Ysc[(j * 16 + q) * 16 + c], acc);
            W[(16 * i + r) * 65 + 16 * j + c] = acc;
          }
        named_bar192();
      }
    } else {
      p1qs();
    }
    __syncthreads();  // (4)

    // ---- T -> hi / lo bf16 planes
    {
      const int i = tid >> 2, part = tid & 3;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t hp[4], lp[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = 16 * part + 8 * half + 2 * e;
          const float x0 = j == i ? 1.f : (j < i ? W[i * 65 + j] : 0.f);
          const float x1 = j + 1 == i ? 1.f : (j + 1 < i ? W[i * 65 + j + 1] : 0.f);
          split2(x0, x1, hp[e], lp[e]);
        }
        const int idx = i * 8 + ((2 * part + half) ^ (i & 7));
        Th[idx] = make_uint4(hp[0], hp[1], hp[2], hp[3]);
        Tl[idx] = make_uint4(lp[0], lp[1], lp[2], lp[3]);
      }
    }
    __syncthreads();  // (5)

    // ---- Tm2[i][j] = qscale (q_i . k_j) exp(G_i - G_j), j <= i  (hi / lo planes, aliases W)
    {
      float ta[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) ta[i][0] = ta[i][1] = ta[i][2] = ta[i][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t a[4];
        ldmatrix_x4(a, &Qb[(16 * mt + (lane & 15)) * 16 + ((2 * ks + (lane >> 4)) ^ (lane & 7))]);
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          if (2 * np + pp <= mt) {
            uint32_t b[4];
            ldmatrix_x4(b, &Kb[cur][(8 * (2 * (2 * np + pp) + (sub >> 1)) + (lane & 7)) * 16 +
                                    ((2 * ks + (sub & 1)) ^ (lane & 7))]);
            mma_bf16_16816(ta[2 * pp], a, b);
            mma_bf16_16816(ta[2 * pp + 1], a, b + 2);
          }
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int nt = 4 * np + e;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int i = 16 * mt + g + 8 * half, j = 8 * nt + 2 * qd;
          float x0 = 0.f, x1 = 0.f;
          if (j <= i) x0 = ta[e][2 * half] * qscale * expf(Gs[i] - Gs[j]);
          if (j + 1 <= i) x1 = ta[e][2 * half + 1] * qscale * expf(Gs[i] - Gs[j + 1]);
          uint32_t hi, lo;
          split2(x0, x1, hi, lo);
          reinterpret_cast<uint32_t*>(&Mh[i * 8 + (nt ^ (i & 7))])[qd] = hi;
          reinterpret_cast<uint32_t*>(&Ml[i * 8 + (nt ^ (i & 7))])[qd] = lo;
        }
      }
    }
    // ---- rhs^T = beta (V - eG P1), u^T = rhs^T T^T
    float u[8][4];
    {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int i = 8 * nt + 2 * qd + (c & 1), v = 16 * warp + g + 8 * (c >> 1);
          const float vv = __bfloat162float(reinterpret_cast<const bf16*>(&Vb[i * 16 + ((v >> 3) ^ (i & 7))])[v & 7]);
          p1[nt][c] = bt[i] * (vv - eG[i] * p1[nt][c]);
          u[nt][c] = 0.f;
        }
      uint32_t rh[4][4], rl[4][4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) acc_to_a(p1, kk, rh[kk], rl[kk]);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          if (16 * kk <= 8 * nt + 7) {
            const int idx = (8 * nt + (lane & 7)) * 8 + ((2 * kk + ((lane >> 3) & 1)) ^ (lane & 7));
            uint32_t bh[2], bl[2];
            ldmatrix_x2(bh, &Th[idx]);
            mma_bf16_16816(u[nt], rh[kk], bh);
            if (PREC) {
              ldmatrix_x2(bl, &Tl[idx]);
              mma_bf16_16816(u[nt], rh[kk], bl);
              mma_bf16_16816(u[nt], rl[kk], bh);
            }
          }
        }
      }
    }
    __syncthreads();  // (6): Tm2 visible; V and Q buffers are free
    if (n + 1 < nsc) {
      load_rows(Qb, qbase, 2048, base + 64, min(64, T - base - 64));
      load_rows(Vb, vbase, 8192, base + 64, min(64, T - base - 64));
    }
    cp_async_commit();

    // ---- O^T = qscale eG (S Q^T) + u^T Tm2^T
    {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) qs_[nt][c] *= qscale * eG[8 * nt + 2 * qd + (c & 1)];
      uint32_t uh[4][4], ul[4][4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) acc_to_a(u, kk, uh[kk], ul[kk]);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          if (16 * kk <= 8 * nt + 7) {
            const int idx = (8 * nt + (lane & 7)) * 8 + ((2 * kk + ((lane >> 3) & 1)) ^ (lane & 7));
            uint32_t bh[2], bl[2];
            ldmatrix_x2(bh, &Mh[idx]);
            mma_bf16_16816(qs_[nt], uh[kk], bh);
            if (PREC) {
              ldmatrix_x2(bl, &Ml[idx]);
              mma_bf16_16816(qs_[nt], uh[kk], bl);
              mma_bf16_16816(qs_[nt], ul[kk], bh);
            }
          }
        }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int i = 8 * nt + 2 * qd + (c & 1), v = 16 * warp + g + 8 * (c >> 1);
          if (i < nr) core[(size_t)(base + i) * 4096 + h * 128 + v] = __float2bfloat16_rn(qs_[nt][c]);
        }
    }
    // ---- S <- eG_63 S + sum_i exp(G_63 - G_i) u_i k_i^T
    {
      const float dl = eG[63];
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) {
        s[jt][0] *= dl;
        s[jt][1] *= dl;
        s[jt][2] *= dl;
        s[jt][3] *= dl;
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) u[nt][c] *= eGL[8 * nt + 2 * qd + (c & 1)];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t ah[4], al[4];
        acc_to_a(u, kk, ah, al);
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
          uint32_t b[4];
          ldmatrix_x4_trans(b, &Kb[cur][(16 * kk + 8 * (sub & 1) + (lane & 7)) * 16 + ((2 * jp + (sub >> 1)) ^ (lane & 7))]);
          mma_bf16_16816(s[2 * jp], ah, b);
          mma_bf16_16816(s[2 * jp + 1], ah, b + 2);
          if (PREC) {
            mma_bf16_16816(s[2 * jp], al, b);
            mma_bf16_16816(s[2 * jp + 1], al, b + 2);
          }
        }
      }
    }
  }
  {
    float* Sg = S_g + (size_t)h * 16384;
#pragma unroll
    for (int jt = 0; jt < 16; ++jt) {
      const int k0 = 8 * jt + 2 * qd, v0 = 16 * warp + g;
      Sg[(size_t)k0 * 128 + v0] = s[jt][0];
      Sg[(size_t)(k0 + 1) * 128 + v0] = s[jt][1];
      Sg[(size_t)k0 * 128 + v0 + 8] = s[jt][2];
      Sg[(size_t)(k0 + 1) * 128 + v0 + 8] = s[jt][3];
    }
  }
}
}  // namespace

void pf_gdn_chunk(const bf16* ql, const bf16* kl, const bf16* conv, const float* glog, const float* beta, float* S, int T, int prec,
                  bf16* core, cudaStream_t s) {
  if (T <= 0) return;
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(gdn_chunk_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, GC_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(gdn_chunk_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, GC_SMEM));
    set = true;
  }
  if (prec)
    gdn_chunk_kernel<1><<<NV, 256, GC_SMEM, s>>>(ql, kl, conv, glog, beta, S, T, core);
  else
    gdn_chunk_kernel<0><<<NV, 256, GC_SMEM, s>>>(ql, kl, conv, glog, beta, S, T, core);
  CUDA_CHECK(cudaGetLastError());
}

void pf_gated_rmsnorm_mx(const bf16* o, const bf16* z, int ldz, const bf16* w128, int T, float eps, bf16* out, uint8_t* oq,
                         uint8_t* os, int ldos, cudaStream_t s) {
  if (T <= 0) return;
  gated_rmsnorm_mx_kernel<<<(unsigned)(T * NV), 128, 0, s>>>(o, z, ldz, w128, eps, out, oq, os, ldos);
  CUDA_CHECK(cudaGetLastError());
}

void pf_gdn_conv(const bf16* qkv, int ldq, const bf16* w, bf16* hist, int T, bf16* out, cudaStream_t s) {
  if (T <= 0) return;
  if (T > 65535) throw std::runtime_error("pf_gdn_conv: T exceeds gridDim.y");
  gdn_conv_kernel<<<dim3(8192 / 256, T), 256, 0, s>>>(qkv, ldq, hist, w, T, out);
  gdn_hist_kernel<<<8192 / 256, 256, 0, s>>>(qkv, ldq, hist, T);
  CUDA_CHECK(cudaGetLastError());
}

void pf_gdn_prep(const bf16* conv, const bf16* ba, const float* A_log, const float* dt_bias, int T, bf16* ql, bf16* kl, float* glog,
                 float* beta, cudaStream_t s) {
  if (T <= 0) return;
  if (T > 65535) throw std::runtime_error("pf_gdn_prep: T exceeds gridDim.y");
  gdn_prep_kernel<<<dim3(32 + NV, T), 128, 0, s>>>(conv, ba, A_log, dt_bias, T, ql, kl, glog, beta);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace q4m
