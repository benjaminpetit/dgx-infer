// S2: DFlash2 block drafter kernels (BF16, one query block of up to 8 rows). See dflash_q4m.hpp. Numerics: bf16 storage between operations, fp32 inside each
// (the BF16 pipeline of vLLM's qwen3_dflash / qwen3_dflash2, tools/q4m_dflash/ref_dflash2.py); the drafter only changes what is proposed, never what is committed.
#include <cuda_fp8.h>

#include <climits>
#include <stdexcept>

#include "engine_q4m/dflash_q4m.hpp"
#include "engine_q4m/fast_common.cuh"
#include "loader/common.hpp"

namespace q4m {
namespace {

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ bool better(float av, int ai, float bv, int bi) { return av > bv || (av == bv && ai < bi); }

// ------------------------------------------------------------------------------------------------------------------ GEMV
template <int TR>
__global__ void __launch_bounds__(128) df_gemv_kernel(const DfGemvArgs a) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.y * 4 + warp;
  const int m0 = blockIdx.x * TR;
  const int nch = a.K >> 8;  // 16-byte chunks per lane
  const bool valid = n < a.N;
  constexpr int U = 8;
  const uint4* wr = reinterpret_cast<const uint4*>(a.w + (size_t)(valid ? n : 0) * a.K);
  uint4 wc[U], wn[U];
#pragma unroll
  for (int u = 0; u < U; ++u) wc[u] = (valid && u < nch) ? ldg16(wr + lane + 32 * u) : make_uint4(0, 0, 0, 0);  // weights before the dependency wait
  pdl_wait();
  float acc[TR];
#pragma unroll
  for (int t = 0; t < TR; ++t) acc[t] = 0.f;
  for (int i0 = 0; i0 < nch; i0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) wn[u] = (valid && i0 + U + u < nch) ? ldg16(wr + lane + 32 * (i0 + U + u)) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int i = i0 + u;
      if (i >= nch) break;
      const int kk = (lane + 32 * i) * 8;
      float wf[8];
      bf16x8_to_f32(wc[u], wf);
      const int sg = kk / a.kseg;
      const int ko = kk - sg * a.kseg;
#pragma unroll
      for (int t = 0; t < TR; ++t) {
        if (m0 + t < a.M) {
          float xf[8];
          const size_t off = (size_t)(m0 + t) * a.xs + ko;
          bf16x8_to_f32(*reinterpret_cast<const uint4*>(a.x[sg] + off), xf);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[t] = fmaf(xf[j], wf[j], acc[t]);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) wc[u] = wn[u];
  }
#pragma unroll
  for (int t = 0; t < TR; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0 && valid && m0 + t < a.M) a.y[(size_t)(m0 + t) * a.ys + n] = f2b_(s);
  }
}


// W8A16: e4m3 weights with a ue8m0 scale per 32 k, bf16 activations; one warp per output row, 16 weights (16 B) per lane and chunk
template <int TR>
__global__ void __launch_bounds__(128) df_gemv_fp8_kernel(const DfGemvArgs a) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.y * 4 + warp;
  const int m0 = blockIdx.x * TR;
  const int nch = a.K >> 9;  // 16-byte chunks per lane
  const bool valid = n < a.N;
  constexpr int U = 4;
  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(a.w) + (size_t)(valid ? n : 0) * a.K;
  const uint8_t* srow = a.sc + (size_t)(valid ? n : 0) * (a.K >> 5);
  uint4 wc[U], wn[U];
  uint32_t sc_c[U], sc_n[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const bool ok = valid && u < nch;
    wc[u] = ok ? ldg16(wrow + (size_t)(lane + 32 * u) * 16) : make_uint4(0, 0, 0, 0);
    sc_c[u] = ok ? ldg_u8(srow + ((lane + 32 * u) >> 1)) : 127u;
  }
  pdl_wait();
  float acc[TR];
#pragma unroll
  for (int t = 0; t < TR; ++t) acc[t] = 0.f;
  for (int i0 = 0; i0 < nch; i0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const bool ok = valid && i0 + U + u < nch;
      wn[u] = ok ? ldg16(wrow + (size_t)(lane + 32 * (i0 + U + u)) * 16) : make_uint4(0, 0, 0, 0);
      sc_n[u] = ok ? ldg_u8(srow + ((lane + 32 * (i0 + U + u)) >> 1)) : 127u;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int i = i0 + u;
      if (i >= nch) break;
      const int kk = (lane + 32 * i) * 16;
      const float pw = __uint_as_float(sc_c[u] << 23);
      float wf[16];
      const uint32_t words[4] = {wc[u].x, wc[u].y, wc[u].z, wc[u].w};
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        float f[4];
        e4m3x4(words[wi], f);
#pragma unroll
        for (int j = 0; j < 4; ++j) wf[4 * wi + j] = f[j] * pw;
      }
      const int sg = kk / a.kseg;
      const int ko = kk - sg * a.kseg;
#pragma unroll
      for (int t = 0; t < TR; ++t) {
        if (m0 + t < a.M) {
          float xf[16];
          const size_t off = (size_t)(m0 + t) * a.xs + ko;
          bf16x8_to_f32(*reinterpret_cast<const uint4*>(a.x[sg] + off), xf);
          bf16x8_to_f32(*reinterpret_cast<const uint4*>(a.x[sg] + off + 8), xf + 8);
#pragma unroll
          for (int j = 0; j < 16; ++j) acc[t] = fmaf(xf[j], wf[j], acc[t]);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      wc[u] = wn[u];
      sc_c[u] = sc_n[u];
    }
  }
#pragma unroll
  for (int t = 0; t < TR; ++t) {
    const float sm = warp_sum(acc[t]);
    if (lane == 0 && valid && m0 + t < a.M) a.y[(size_t)(m0 + t) * a.ys + n] = f2b_(sm);
  }
}

// DQ: W4A16 (NVFP4 weight-only: e2m1 codes, e4m3 scale per 16 k, one global scale), bf16 activations; one warp per output row, 32 weights (16 B) per lane and chunk
template <int TR>
__global__ void __launch_bounds__(128) df_gemv_fp4_kernel(const DfGemvArgs a) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.y * 4 + warp;
  const int m0 = blockIdx.x * TR;
  const int nch = a.K >> 10;  // 32-k chunks per lane (<= 6)
  const bool valid = n < a.N;
  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(a.w) + (size_t)(valid ? n : 0) * (a.K >> 1);
  const uint8_t* srow = a.sc4 + (size_t)(valid ? n : 0) * (a.K >> 4);
  uint4 wc[6];
  uint32_t sc[6];
#pragma unroll
  for (int u = 0; u < 6; ++u) {
    const bool ok = valid && u < nch;
    wc[u] = ok ? ldg16(wrow + (size_t)(lane + 32 * u) * 16) : make_uint4(0, 0, 0, 0);
    sc[u] = ok ? ldg_u16(srow + (size_t)(lane + 32 * u) * 2) : 0u;
  }
  pdl_wait();
  float acc[TR];
#pragma unroll
  for (int t = 0; t < TR; ++t) acc[t] = 0.f;
#pragma unroll
  for (int u = 0; u < 6; ++u) {
    if (u >= nch) break;
    const int kk = (lane + 32 * u) * 32;
    const float s2[2] = {e4m3_to_f32((uint8_t)(sc[u] & 0xff)), e4m3_to_f32((uint8_t)(sc[u] >> 8))};
    const uint32_t words[4] = {wc[u].x, wc[u].y, wc[u].z, wc[u].w};
    float wf[32];
#pragma unroll
    for (int wi = 0; wi < 4; ++wi)
#pragma unroll
      for (int j = 0; j < 8; ++j) wf[8 * wi + j] = e2m1_fast((words[wi] >> (4 * j)) & 15u) * s2[wi >> 1];
    const int sg = kk / a.kseg;
    const int ko = kk - sg * a.kseg;
#pragma unroll
    for (int t = 0; t < TR; ++t) {
      if (m0 + t < a.M) {
        const size_t off = (size_t)(m0 + t) * a.xs + ko;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          float xf[8];
          bf16x8_to_f32(*reinterpret_cast<const uint4*>(a.x[sg] + off + 8 * h), xf);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[t] = fmaf(xf[j], wf[8 * h + j], acc[t]);
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TR; ++t) {
    const float sm = warp_sum(acc[t]) * a.gs;
    if (lane == 0 && valid && m0 + t < a.M) a.y[(size_t)(m0 + t) * a.ys + n] = f2b_(sm);
  }
}

// K1.1: SwiGLU once per input element (was: recomputed by every output-row warp inside the down GEMV). In place: h[j] = bf16(silu(g[j]) * u[j]) overwrites the
// gate half of each [gate | up] row; the expression is the one of the GEMV prologue (bitwise the same x fed to the same fma chain).
__global__ void __launch_bounds__(256) df_swiglu_kernel(bf16* gu, int rows) {
  pdl_wait();
  const int i = blockIdx.x * 256 + threadIdx.x;  // one 8-element chunk
  if (i >= rows * (DF_INTER / 8)) return;
  const int r = i / (DF_INTER / 8), c = (i - r * (DF_INTER / 8)) * 8;
  bf16* g = gu + (size_t)r * (2 * DF_INTER) + c;
  float gf[8], uf[8], xf[8];
  bf16x8_to_f32(*reinterpret_cast<const uint4*>(g), gf);
  bf16x8_to_f32(*reinterpret_cast<const uint4*>(g + DF_INTER), uf);
  uint4 o;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int j = 0; j < 8; ++j) xf[j] = bfr(gf[j] / (1.f + __expf(-gf[j])) * uf[j]);
#pragma unroll
  for (int j = 0; j < 4; ++j) ow[j] = (uint32_t)__bfloat16_as_ushort(f2b_(xf[2 * j])) | ((uint32_t)__bfloat16_as_ushort(f2b_(xf[2 * j + 1])) << 16);
  *reinterpret_cast<uint4*>(g) = o;
}

// quantisation: one warp per block of 32 weights
__global__ void df_quant_kernel(const bf16* w, long nblk, uint8_t* q, uint8_t* sc) {
  const long b = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (b >= nblk) return;
  const float v = b2f_(w[b * 32 + lane]);
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  int e = am > 0.f ? (int)ceilf(log2f(am / 448.f)) : -126;
  e = max(-126, min(e, 127));
  const float s = exp2f((float)e);
  const float x = fminf(fmaxf(v / s, -448.f), 448.f);
  q[b * 32 + lane] = (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
  if (lane == 0) sc[b] = (uint8_t)(e + 127);
}

__global__ void df_rmsnorm_kernel(const bf16* h, const bf16* res_in, bf16* res_out, const bf16* w, bf16* out, float eps) {
  __shared__ float red[8];
  pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
  const size_t base = (size_t)r * DF_H + tid * 8;
  float v[8], hv[8];
  bf16x8_to_f32(*reinterpret_cast<const uint4*>(h + base), hv);
  if (res_in) {
    float rv[8];
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(res_in + base), rv);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = bfr(hv[j] + rv[j]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = hv[j];
  }
  if (res_out) {
    uint4 o;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bf16 b0 = f2b_(v[2 * j]), b1 = f2b_(v[2 * j + 1]);
      ow[j] = (uint32_t)__bfloat16_as_ushort(b0) | ((uint32_t)__bfloat16_as_ushort(b1) << 16);
    }
    *reinterpret_cast<uint4*>(res_out + base) = o;
  }
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) ss += v[j] * v[j];
  ss = warp_sum(ss);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float inv = rsqrtf(tot / (float)DF_H + eps);
  float wf[8];
  bf16x8_to_f32(*reinterpret_cast<const uint4*>(w + tid * 8), wf);
  uint4 o;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const bf16 b0 = f2b_(v[2 * j] * inv * wf[2 * j]), b1 = f2b_(v[2 * j + 1] * inv * wf[2 * j + 1]);
    ow[j] = (uint32_t)__bfloat16_as_ushort(b0) | ((uint32_t)__bfloat16_as_ushort(b1) << 16);
  }
  *reinterpret_cast<uint4*>(out + base) = o;
}

__global__ void df_embed_kernel(const bf16* E, const int32_t* tok_ptr, bf16* X) {
  pdl_wait();
  const int r = blockIdx.x;
  const int tok = r == 0 ? *tok_ptr : DF_MASK_TOKEN;
  const size_t i = threadIdx.x * 8;
  *reinterpret_cast<uint4*>(X + (size_t)r * DF_H + i) = *reinterpret_cast<const uint4*>(E + (size_t)tok * DF_H + i);
}

__global__ void df_conv_kernel(const bf16* x, const bf16* coef, const bf16* base, int side, bf16* out) {
  pdl_wait();
  const int r = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int g = c >> 4;
  const bf16* cr = coef + (size_t)r * 512 + side * 256;
  const float c0 = b2f_(base[(size_t)(side * 2 + 0) * DF_H + c]) + b2f_(cr[g]);
  float o = c0 * b2f_(x[(size_t)r * DF_H + c]);
  if (r > 0) {
    const float c1 = b2f_(base[(size_t)(side * 2 + 1) * DF_H + c]) + b2f_(cr[128 + g]);
    o = fmaf(c1, b2f_(x[(size_t)(r - 1) * DF_H + c]), o);
  }
  out[(size_t)r * DF_H + c] = f2b_(o);
}

// ------------------------------------------------------------------------------------------------------------------ rope + ring store
// grid (rows, heads, layers): heads = [q heads][2 k heads][2 v heads]; block 64 threads (dims d and d + 64)
__global__ void __launch_bounds__(64) df_rope_kernel(const DfRopeArgs a) {
  __shared__ float red[2];
  pdl_wait();
  const int row = blockIdx.x, hh = blockIdx.y, layer = blockIdx.z, d = threadIdx.x;
  const int nq = a.q_cols >= 0 ? DF_NH : 0;
  const int pos = *a.posp + a.pos_bias + row;
  const bf16* in = a.in + (size_t)row * a.in_stride;
  int kind;  // 0 q, 1 k, 2 v
  int head;
  if (hh < nq) {
    kind = 0;
    head = hh;
  } else if (hh < nq + DF_NKV) {
    kind = 1;
    head = hh - nq;
  } else {
    kind = 2;
    head = hh - nq - DF_NKV;
  }
  const int col = kind == 0 ? a.q_cols + head * DF_HD : kind == 1 ? a.k_col + layer * a.layer_cols + head * DF_HD : a.v_col + layer * a.layer_cols + head * DF_HD;
  const float x1 = b2f_(in[col + d]), x2 = b2f_(in[col + d + 64]);
  const int slot = ((pos % DF_RING) + DF_RING) % DF_RING;
  if (kind == 2) {
    bf16* dst = a.vring + (size_t)layer * a.ring_stride + ((size_t)slot * DF_NKV + head) * DF_HD;
    dst[d] = f2b_(x1);
    dst[d + 64] = f2b_(x2);
    return;
  }
  float ss = warp_sum(x1 * x1 + x2 * x2);
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / (float)DF_HD + a.eps);
  const bf16* nw = kind == 0 ? a.qn : a.kn[layer];
  const float n1 = bfr(x1 * inv * b2f_(nw[d])), n2 = bfr(x2 * inv * b2f_(nw[d + 64]));
  const float invf = 1.0f / powf(1.0e7f, (float)(2 * d) / (float)DF_HD);
  const float fr = (float)pos * invf;
  float c, s;
  sincosf(fr, &s, &c);
  if (a.rope_bf16) {
    c = bfr(c);
    s = bfr(s);
  }
  const bf16 o1 = f2b_(__fsub_rn(__fmul_rn(n1, c), __fmul_rn(n2, s)));
  const bf16 o2 = f2b_(__fadd_rn(__fmul_rn(n2, c), __fmul_rn(n1, s)));
  bf16* dst = kind == 0 ? a.qout + ((size_t)row * DF_NH + head) * DF_HD : a.kring + (size_t)layer * a.ring_stride + ((size_t)slot * DF_NKV + head) * DF_HD;
  dst[d] = o1;
  dst[d + 64] = o2;
}

// ------------------------------------------------------------------------------------------------------------------ attention
constexpr int ATT_KS = 130;  // bf16 row stride of the K / V tile (65 words: conflict free)
constexpr size_t ATT_SMEM = (size_t)64 * 128 * 4 * 2 + (size_t)128 * ATT_KS * 2;  // Qs + Ps (f32 [64][128]) + tile

// grid (kv head, chunk of 128 key positions), 256 threads. Vector v = row * 8 + (head % 8), V = rows * 8 <= 64.
__global__ void __launch_bounds__(256) df_attn_part_kernel(const DfAttnArgs a) {
  extern __shared__ __align__(16) unsigned char sm[];
  float* Qs = reinterpret_cast<float*>(sm);
  float* Ps = Qs + 64 * 128;
  bf16* tile = reinterpret_cast<bf16*>(Ps + 64 * 128);
  const int kvh = blockIdx.x, ch = blockIdx.y, tid = threadIdx.x;
  const int V = a.rows * 8;
  pdl_wait();
  const int pos0 = *a.posp;
  const int lo = pos0 - (DF_WIN - 1) + ch * 128;  // first key position of this chunk
  // q (f32) of the 8 heads of this kv head for every row
  for (int i = tid; i < V * 128; i += 256) {
    const int v = i >> 7, d = i & 127;
    Qs[i] = b2f_(a.q[((size_t)(v >> 3) * DF_NH + kvh * 8 + (v & 7)) * DF_HD + d]);
  }
  // K tile: key j = position lo + j
  for (int i = tid; i < 128 * 16; i += 256) {
    const int j = i >> 4, c = i & 15;
    const int p = lo + j;
    uint4 w = make_uint4(0, 0, 0, 0);
    if (p >= 0 && p <= pos0 + a.rows - 1) {
      const int slot = p % DF_RING;
      w = *reinterpret_cast<const uint4*>(a.kring + ((size_t)slot * DF_NKV + kvh) * DF_HD + c * 8);
    }
    uint32_t* t32 = reinterpret_cast<uint32_t*>(tile + (size_t)j * ATT_KS) + c * 4;
    t32[0] = w.x;
    t32[1] = w.y;
    t32[2] = w.z;
    t32[3] = w.w;
  }
  __syncthreads();
  {
    const int j = tid & 127, vh = tid >> 7;
    float acc[32];
#pragma unroll
    for (int vi = 0; vi < 32; ++vi) acc[vi] = 0.f;
    const uint32_t* kr = reinterpret_cast<const uint32_t*>(tile + (size_t)j * ATT_KS);
    for (int d2 = 0; d2 < 64; ++d2) {
      const uint32_t kw = kr[d2];
      const float k0 = __uint_as_float(kw << 16), k1 = __uint_as_float(kw & 0xffff0000u);
#pragma unroll
      for (int vi = 0; vi < 32; ++vi) {
        const int v = vh + 2 * vi;
        if (v < V) {
          const float2 q2 = *reinterpret_cast<const float2*>(Qs + v * 128 + 2 * d2);
          acc[vi] = fmaf(q2.x, k0, fmaf(q2.y, k1, acc[vi]));
        }
      }
    }
    const int p = lo + j;
#pragma unroll
    for (int vi = 0; vi < 32; ++vi) {
      const int v = vh + 2 * vi;
      if (v < V) {
        const int qp = pos0 + (v >> 3);
        const bool ok = p >= 0 && p <= qp && p > qp - DF_WIN;
        Ps[v * 128 + j] = ok ? acc[vi] * 0.08838834764831845f : -INFINITY;
      }
    }
  }
  __syncthreads();
  // per vector: chunk max / sum of exp
  const int warp = tid >> 5, lane = tid & 31;
  for (int v = warp; v < V; v += 8) {
    float m = -INFINITY;
    for (int j = lane; j < 128; j += 32) m = fmaxf(m, Ps[v * 128 + j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.f;
    for (int j = lane; j < 128; j += 32) {
      const float e = m == -INFINITY ? 0.f : __expf(Ps[v * 128 + j] - m);
      Ps[v * 128 + j] = e;
      l += e;
    }
    l = warp_sum(l);
    if (lane == 0) {
      a.part_ml[((size_t)(kvh * DF_NCH + ch) * 64 + v) * 2] = m;
      a.part_ml[((size_t)(kvh * DF_NCH + ch) * 64 + v) * 2 + 1] = l;
    }
  }
  __syncthreads();
  // V tile (reuses the K tile)
  for (int i = tid; i < 128 * 16; i += 256) {
    const int j = i >> 4, c = i & 15;
    const int p = lo + j;
    uint4 w = make_uint4(0, 0, 0, 0);
    if (p >= 0 && p <= pos0 + a.rows - 1) {
      const int slot = p % DF_RING;
      w = *reinterpret_cast<const uint4*>(a.vring + ((size_t)slot * DF_NKV + kvh) * DF_HD + c * 8);
    }
    uint32_t* t32 = reinterpret_cast<uint32_t*>(tile + (size_t)j * ATT_KS) + c * 4;
    t32[0] = w.x;
    t32[1] = w.y;
    t32[2] = w.z;
    t32[3] = w.w;
  }
  __syncthreads();
  {
    const int d = tid & 127, vh = tid >> 7;
    float acc[32];
#pragma unroll
    for (int vi = 0; vi < 32; ++vi) acc[vi] = 0.f;
    for (int j = 0; j < 128; ++j) {
      const float vv = b2f_(tile[(size_t)j * ATT_KS + d]);
#pragma unroll
      for (int vi = 0; vi < 32; ++vi) {
        const int v = vh + 2 * vi;
        if (v < V) acc[vi] = fmaf(Ps[v * 128 + j], vv, acc[vi]);
      }
    }
#pragma unroll
    for (int vi = 0; vi < 32; ++vi) {
      const int v = vh + 2 * vi;
      if (v < V) a.part_acc[(((size_t)(kvh * DF_NCH + ch) * 64) + v) * 128 + d] = acc[vi];
    }
  }
}

// grid (rows * 16), 128 threads
__global__ void df_attn_comb_kernel(const DfAttnArgs a) {
  pdl_wait();
  const int row = blockIdx.x >> 4, head = blockIdx.x & 15, d = threadIdx.x;
  const int kvh = head >> 3, v = row * 8 + (head & 7);
  float m = -INFINITY;
  for (int c = 0; c < DF_NCH; ++c) m = fmaxf(m, a.part_ml[((size_t)(kvh * DF_NCH + c) * 64 + v) * 2]);
  float L = 0.f, o = 0.f;
  for (int c = 0; c < DF_NCH; ++c) {
    const size_t q = (size_t)(kvh * DF_NCH + c) * 64 + v;
    const float mc = a.part_ml[q * 2];
    const float w = mc == -INFINITY ? 0.f : __expf(mc - m);
    L += a.part_ml[q * 2 + 1] * w;
    o = fmaf(a.part_acc[q * 128 + d], w, o);
  }
  a.out[(size_t)row * DF_H + head * DF_HD + d] = f2b_(L > 0.f ? o / L : 0.f);
}

// ------------------------------------------------------------------------------------------------------------------ top-16
// grid (chunks, rows), 256 threads: top-16 (value desc, position asc) of 2048 positions of one logits row
__global__ void __launch_bounds__(256) df_top16_part_kernel(const bf16* logits, int nd, float* pval, int32_t* ppos) {
  __shared__ float sv[DF_TOPCH];
  __shared__ float wv[8];
  __shared__ int wi[8];
  pdl_wait();
  const int ch = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const int p0 = ch * DF_TOPCH;
  const bf16* lg = logits + (size_t)row * nd;
  for (int i = tid; i < DF_TOPCH; i += 256) sv[i] = p0 + i < nd ? b2f_(lg[p0 + i]) : -INFINITY;
  __syncthreads();
  const int nch = gridDim.x;
  for (int r = 0; r < DF_KSEL; ++r) {
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < DF_TOPCH / 256; ++j) {
      const int i = tid + 256 * j;
      const float v = sv[i];
      if (v > bv) {
        bv = v;
        bi = i;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if ((tid & 31) == 0) {
      wv[tid >> 5] = bv;
      wi[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float v = wv[0];
      int i = wi[0];
      for (int w = 1; w < 8; ++w)
        if (better(wv[w], wi[w], v, i)) {
          v = wv[w];
          i = wi[w];
        }
      pval[((size_t)row * nch + ch) * DF_KSEL + r] = v;
      ppos[((size_t)row * nch + ch) * DF_KSEL + r] = i == INT_MAX ? INT_MAX : p0 + i;
      if (i != INT_MAX) sv[i] = -INFINITY;
    }
    __syncthreads();
  }
}

// grid (rows), 256 threads: merge the per-chunk top-16 of a row
__global__ void __launch_bounds__(256) df_top16_merge_kernel(const float* pval, const int32_t* ppos, int nch, const int32_t* map, int32_t* cand_tok, float* cand_val) {
  extern __shared__ __align__(16) unsigned char sm[];
  float* sv = reinterpret_cast<float*>(sm);
  int* sp = reinterpret_cast<int*>(sv + nch * DF_KSEL);
  __shared__ float wv[8];
  __shared__ int wi[8], wp[8];
  pdl_wait();
  const int row = blockIdx.x, tid = threadIdx.x;
  const int n = nch * DF_KSEL;
  for (int i = tid; i < n; i += 256) {
    sv[i] = pval[(size_t)row * n + i];
    sp[i] = ppos[(size_t)row * n + i];
  }
  __syncthreads();
  for (int r = 0; r < DF_KSEL; ++r) {
    float bv = -INFINITY;
    int bp = INT_MAX, bi = -1;
    for (int i = tid; i < n; i += 256) {
      const float v = sv[i];
      if (v > -INFINITY && better(v, sp[i], bv, bp)) {
        bv = v;
        bp = sp[i];
        bi = i;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int op = __shfl_xor_sync(0xffffffffu, bp, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (better(ov, op, bv, bp)) {
        bv = ov;
        bp = op;
        bi = oi;
      }
    }
    if ((tid & 31) == 0) {
      wv[tid >> 5] = bv;
      wp[tid >> 5] = bp;
      wi[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float v = wv[0];
      int p = wp[0], i = wi[0];
      for (int w = 1; w < 8; ++w)
        if (better(wv[w], wp[w], v, p)) {
          v = wv[w];
          p = wp[w];
          i = wi[w];
        }
      cand_val[row * DF_KSEL + r] = v;
      cand_tok[row * DF_KSEL + r] = (p == INT_MAX) ? 0 : (map ? map[p] : p);
      if (i >= 0) sv[i] = -INFINITY;
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------------------------------------------ selector walk (greedy)
// one block of 512 threads (16 warps): step s scores the 16 candidates of row s given the previously chosen token
__global__ void __launch_bounds__(512) df_walk_kernel(const DfWalkArgs a) {
  __shared__ float pg[DF_RANK];
  __shared__ float sc[DF_KSEL];
  __shared__ int chosen;
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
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
      int bi = 0;
      float bv = sc[0];
      for (int i = 1; i < DF_KSEL; ++i)
        if (sc[i] > bv) {
          bv = sc[i];
          bi = i;
        }
      chosen = bi;
      a.idx[s] = bi;
      for (int i = 0; i < DF_KSEL; ++i) a.scores[s * DF_KSEL + i] = sc[i];
      const int tok = a.cand_tok[s * DF_KSEL + bi];
      a.draft[s] = tok;
      a.conf[s] = 1.0f;
    }
    __syncthreads();
    prev = a.cand_tok[s * DF_KSEL + chosen];
    __syncthreads();
  }
  if (tid == 0) *a.n_prod = a.rows;
}

// ------------------------------------------------------------------------------------------------------------------ prefill tap copy
__global__ void df_tapcopy_kernel(const bf16* bi, int T, int pos0, int tap, bf16* ring) {
  const int r0 = max(0, T - DF_CTXMAX);
  const int r = r0 + blockIdx.x;
  const int slot = (pos0 + r) % DF_CTXMAX;
  *reinterpret_cast<uint4*>(ring + (size_t)slot * DF_KTAP + tap * DF_H + threadIdx.x * 8) = *reinterpret_cast<const uint4*>(bi + (size_t)r * DF_H + threadIdx.x * 8);
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------ launchers
void df_gemv(const DfGemvArgs& a, cudaStream_t s) {
  if (a.K % 256 != 0 || a.kseg <= 0 || a.kseg % 8 != 0) throw std::runtime_error("df_gemv: bad K / kseg");
  if (a.sc4) {
    if (a.K % 1024 != 0 || a.K > 6144 || a.kseg % 32 != 0) throw std::runtime_error("df_gemv: fp4 needs K % 1024 == 0, K <= 6144, kseg % 32 == 0");
    if (a.M <= 4) launch_pdl(df_gemv_fp4_kernel<4>, dim3((a.M + 3) / 4, (a.N + 3) / 4), dim3(128), 0, s, a);
    else launch_pdl(df_gemv_fp4_kernel<8>, dim3((a.M + 7) / 8, (a.N + 3) / 4), dim3(128), 0, s, a);
    return;
  }
  if (a.sc) {
    if (a.K % 512 != 0) throw std::runtime_error("df_gemv: fp8 needs K % 512 == 0");
    if (a.M <= 4) launch_pdl(df_gemv_fp8_kernel<4>, dim3((a.M + 3) / 4, (a.N + 3) / 4), dim3(128), 0, s, a);
    else launch_pdl(df_gemv_fp8_kernel<8>, dim3((a.M + 7) / 8, (a.N + 3) / 4), dim3(128), 0, s, a);
    return;
  }
  if (a.M <= 4) launch_pdl(df_gemv_kernel<4>, dim3((a.M + 3) / 4, (a.N + 3) / 4), dim3(128), 0, s, a);
  else launch_pdl(df_gemv_kernel<8>, dim3((a.M + 7) / 8, (a.N + 3) / 4), dim3(128), 0, s, a);
}
void df_swiglu(bf16* gu, int rows, cudaStream_t s) {
  launch_pdl(df_swiglu_kernel, dim3((rows * (DF_INTER / 8) + 255) / 256), dim3(256), 0, s, gu, rows);
}
void df_quantize(const bf16* w, long nrows, int K, uint8_t* q, uint8_t* sc, cudaStream_t s) {
  const long nblk = nrows * (K / 32);
  df_quant_kernel<<<(unsigned)((nblk + 7) / 8), 256, 0, s>>>(w, nblk, q, sc);
}
void df_rmsnorm(const bf16* h, const bf16* res_in, bf16* res_out, const bf16* w, bf16* out, int rows, float eps, cudaStream_t s) {
  launch_pdl(df_rmsnorm_kernel, dim3(rows), dim3(256), 0, s, h, res_in, res_out, w, out, eps);
}
void df_embed_q(const bf16* E, const int32_t* tok_ptr, bf16* X, int rows, cudaStream_t s) { launch_pdl(df_embed_kernel, dim3(rows), dim3(256), 0, s, E, tok_ptr, X); }
void df_conv(const bf16* x, const bf16* coef, const bf16* base, int side, bf16* out, int rows, cudaStream_t s) {
  launch_pdl(df_conv_kernel, dim3(DF_H / 256, rows), dim3(256), 0, s, x, coef, base, side, out);
}
void df_rope_store(const DfRopeArgs& a, cudaStream_t s) {
  const int heads = (a.q_cols >= 0 ? DF_NH : 0) + 2 * DF_NKV;
  launch_pdl(df_rope_kernel, dim3(a.rows, heads, a.layers), dim3(64), 0, s, a);
}
void df_attn_setup() {
  CUDA_CHECK(cudaFuncSetAttribute(df_attn_part_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ATT_SMEM));
}
void df_attn(const DfAttnArgs& a, cudaStream_t s) {
  if (a.rows < 1 || a.rows > DF_MAXQ) throw std::runtime_error("df_attn: 1..8 rows");
  launch_pdl(df_attn_part_kernel, dim3(DF_NKV, DF_NCH), dim3(256), ATT_SMEM, s, a);
  launch_pdl(df_attn_comb_kernel, dim3(a.rows * DF_NH), dim3(128), 0, s, a);
}
void df_top16_part(const bf16* logits, int nd, int rows, float* pval, int32_t* ppos, cudaStream_t s) {
  launch_pdl(df_top16_part_kernel, dim3((nd + DF_TOPCH - 1) / DF_TOPCH, rows), dim3(256), 0, s, logits, nd, pval, ppos);
}
void df_top16_merge(const float* pval, const int32_t* ppos, int nch, const int32_t* map, int rows, int32_t* cand_tok, float* cand_val, cudaStream_t s) {
  const size_t smem = (size_t)nch * DF_KSEL * 8;
  if (smem > 48 * 1024) throw std::runtime_error("df_top16_merge: too many chunks");
  launch_pdl(df_top16_merge_kernel, dim3(rows), dim3(256), smem, s, pval, ppos, nch, map, cand_tok, cand_val);
}
void df_walk(const DfWalkArgs& a, cudaStream_t s) { launch_pdl(df_walk_kernel, dim3(1), dim3(512), 0, s, a); }
void df_tapcopy(const bf16* bi, int T, int pos0, int tap, bf16* ring, cudaStream_t s) {
  const int n = std::min(T, DF_CTXMAX);
  df_tapcopy_kernel<<<n, 256, 0, s>>>(bi, T, pos0, tap, ring);
}

}  // namespace q4m
