// Multi-row segment-table GEMV for the Q5 verify pass and the MTP drafter (specialised copy of fast_gemv.cu with T activation rows).
// One warp per output row (grid-stride, up to four segments per launch); the weights of a row are loaded once and dotted against T
// activation rows held in shared memory as bf16 (the raw bf16 activation, or the MXFP8 qdq value: both exactly representable). Per row the
// arithmetic is that of gemv_kernel (same lane / chunk mapping, same fmaf order, same butterfly), so row t equals the T = 1 result bit for bit.
#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/screen_head.hpp"  // SH2
#include "engine_q4m/tc_rows_dispatch.hpp"  // TC1

namespace q4m {
namespace {

struct SegSel {
  const uint8_t* wb;
  const uint8_t* sb;
  bf16* y;
  int n, fmt, epi, aq, ystride;
};
__device__ __forceinline__ SegSel select_seg(const RGemvParams& p, int r) {
  int sg = 0;
  SegSel g{p.seg[0].w, p.seg[0].sc, p.seg[0].y, 0, p.seg[0].fmt, p.seg[0].epi, p.seg[0].aq, p.seg[0].ystride};
#pragma unroll
  for (int s = 1; s < 4; ++s)
    if (s < p.nseg && r >= p.row0[s]) {
      sg = s;
      g = SegSel{p.seg[s].w, p.seg[s].sc, p.seg[s].y, 0, p.seg[s].fmt, p.seg[s].epi, p.seg[s].aq, p.seg[s].ystride};
    }
  g.n = r - p.row0[sg];
  return g;
}

// KK = K, or 4097 for "K = 4096 with BF16 segments" (the drafter's o_proj): the BF16 K = 4096 row needs twice the registers of the MXFP8 one
template <int KK>
struct RowRegs {
  static constexpr int K = KK > 4096 ? 4096 : KK;
  uint4 w[KK > 4096 ? 16 : (K == 4096 ? 8 : K / 256)];  // BF16: K / 256 chunks of 8 per lane; MXFP8: K / 512 chunks of 16
  uint32_t s[K / 512];
};
template <int KK>
__device__ __forceinline__ void load_row(RowRegs<KK>& R, const SegSel& g, int lane) {
  constexpr int K = KK > 4096 ? 4096 : KK;
  if (g.fmt == GFMT_MXFP8) {
    constexpr int NC = K / 512;
    const uint8_t* wr = g.wb + (size_t)g.n * K;
    const uint8_t* sr = g.sb + (size_t)g.n * (K / 32);
#pragma unroll
    for (int i = 0; i < NC; ++i) {
      const int c = lane + 32 * i;
      R.w[i] = ldg16(wr + c * 16);
      R.s[i] = ldg_u8(sr + (c >> 1));
    }
  } else if constexpr (K == 2048 || KK > 4096) {
    const uint8_t* wr = g.wb + (size_t)g.n * K * 2;
#pragma unroll
    for (int i = 0; i < K / 256; ++i) R.w[i] = ldg16(wr + (size_t)(lane + 32 * i) * 16);
  }
}

__device__ __forceinline__ int pk(int k) { return k + (k >> 5) * 8; }  // padded bf16 index (16 B per 32 elements)
__device__ __forceinline__ float lo_(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// 16 k of MXFP8 weights (16 B) with block scale pw against 16 smem bf16 of each of the T rows (same order and expressions as dot_mxfp8_chunk: per
// element fma(x, f * pw, acc)); the weights are decoded and scaled once and the T fma chains run side by side
template <int T>
__device__ __forceinline__ void rdot_mxfp8_rows(uint4 w, float pw, const bf16* xb, int rowstride, int koff, float (&acc)[T]) {
  const uint32_t words[4] = {w.x, w.y, w.z, w.w};
  float wf[16];
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    float f[4];
    e4m3x4(words[wi], f);
#pragma unroll
    for (int k = 0; k < 4; ++k) wf[4 * wi + k] = f[k] * pw;
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const bf16* xp = xb + (size_t)t * rowstride + koff;
    const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float a = acc[t];
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      a = fmaf(lo_(xw[2 * wi]), wf[4 * wi], a);
      a = fmaf(hi_(xw[2 * wi]), wf[4 * wi + 1], a);
      a = fmaf(lo_(xw[2 * wi + 1]), wf[4 * wi + 2], a);
      a = fmaf(hi_(xw[2 * wi + 1]), wf[4 * wi + 3], a);
    }
    acc[t] = a;
  }
}
// 8 k of BF16 weights against 8 smem bf16 (same order as dot_bf16_chunk)
__device__ __forceinline__ float rdot_bf16(uint4 w, const bf16* xp, float acc) {
  float f[8];
  bf16x8_to_f32(w, f);
  const uint4 x = *reinterpret_cast<const uint4*>(xp);
  const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    acc = fmaf(lo_(xw[j]), f[2 * j], acc);
    acc = fmaf(hi_(xw[j]), f[2 * j + 1], acc);
  }
  return acc;
}

template <int KK, int T>
__global__ void __launch_bounds__(256, (KK > 4096 || T > 4) ? 1 : 2) rgemv_kernel(const RGemvParams p) {
  constexpr int K = KK > 4096 ? 4096 : KK;
  constexpr int KPB = K + K / 32 * 8;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __shared__ float red_v[T][8];
  __shared__ int red_i[T][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int total = p.row0[p.nseg];
  const int stride = gridDim.x * 8;
  const int r_first = blockIdx.x * 8 + warp;

  bool need_raw = false, need_q = false;
#pragma unroll
  for (int s = 0; s < 4; ++s)
    if (s < p.nseg) (p.seg[s].aq ? need_q : need_raw) = true;
  const bool gnorm = p.pro == PRO_GDNNORM && !p.xq;
  if (gnorm || p.xq) need_raw = false, need_q = true;
  bf16* xr = reinterpret_cast<bf16*>(smem_raw);                       // [T][KPB]
  bf16* xq = xr + (need_raw ? (size_t)T * KPB : 0);                  // [T][KPB]

  RowRegs<KK> R;
  SegSel g{};
  if (r_first < total) {
    g = select_seg(p, r_first);
    load_row<KK>(R, g, lane);
  }
  pdl_wait();
  if (p.active && *p.active == 0) {  // chain-skip: the launch does nothing (weights of one row per warp were requested above)
    if (p.am_val && tid < T) {
      p.am_val[(size_t)tid * p.am_stride + blockIdx.x] = -INFINITY;
      p.am_idx[(size_t)tid * p.am_stride + blockIdx.x] = INT_MAX;
    }
    return;
  }

  constexpr int NG = K / 32 / 8;  // 32-element groups per warp
  if (p.xq) {  // the activations are already the MXFP8 qdq values (rquant_rows / rgnorm_rows ran once per row): a copy into the padded layout
    for (int idx = tid; idx < T * (K / 8); idx += 256) {
      const int t = idx / (K / 8), q = idx % (K / 8);
      *reinterpret_cast<uint4*>(xq + (size_t)t * KPB + pk(q * 8)) = *reinterpret_cast<const uint4*>(p.xq + (size_t)t * p.xstride + q * 8);
    }
  } else if (gnorm) {
    float nwv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) nwv[q] = ldbf(p.gnorm_w + q * 32 + lane);
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const int h = warp + 8 * jj;
        float xv[4], zv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          xv[q] = ldbf(p.x + (size_t)t * p.xstride + h * 128 + q * 32 + lane);
          zv[q] = ldbf(p.z + (size_t)t * p.xstride + h * 128 + q * 32 + lane);
        }
        float ss = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float v = xv[q] * xv[q];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          ss += v;
        }
        const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.f), p.eps));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float v = __fmul_rn(__fmul_rn(xv[q], r), nwv[q]);
          v = __fmul_rn(v, sigmoidf_(zv[q]));
          const bf16 yb = __float2bfloat16_rn(v);
          const float yf = __bfloat162float(yb);
          uint8_t qq, sb;
          xq[(size_t)t * KPB + pk(h * 128 + q * 32 + lane)] = __float2bfloat16_rn(mxfp8_quant_lane(yf, qq, sb));
        }
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float vx[NG];
#pragma unroll
      for (int j = 0; j < NG; ++j) vx[j] = ldbf(p.x + (size_t)t * p.xstride + (warp + 8 * j) * 32 + lane);
#pragma unroll
      for (int j = 0; j < NG; ++j) {
        const int gg = warp + 8 * j;
        const float v = vx[j];
        if (need_raw) xr[(size_t)t * KPB + pk(gg * 32 + lane)] = __float2bfloat16_rn(v);
        if (need_q) {
          uint8_t q, sb;
          xq[(size_t)t * KPB + pk(gg * 32 + lane)] = __float2bfloat16_rn(mxfp8_quant_lane(v, q, sb));
        }
      }
    }
  }
  __syncthreads();
  pdl_trigger();

  float bv[T];
  int bi[T];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    bv[t] = -INFINITY;
    bi[t] = INT_MAX;
  }
  for (int r = r_first; r < total; r += stride) {
    if (r != r_first) {
      g = select_seg(p, r);
      load_row<KK>(R, g, lane);
    }
    const int n = g.n, epi = g.epi;
    float xres[T][4], injv[T][4];
    if (epi == EPI_COMBINE) {
#pragma unroll
      for (int t = 0; t < T; ++t)
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          xres[t][s] = ldbf(p.Xres + (size_t)t * 8192 + s * 2048 + n);
          injv[t][s] = ldbf(p.inj + t * 8 + s);
        }
    }
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    if (g.fmt == GFMT_MXFP8) {
      constexpr int NC = K / 512;
#pragma unroll
      for (int i = 0; i < NC; ++i) {
        const int c = lane + 32 * i;
        rdot_mxfp8_rows<T>(R.w[i], ue8m0_pow2(R.s[i]), g.aq ? xq : xr, KPB, pk(c * 16), acc);
      }
    } else if constexpr (K == 2048 || KK > 4096) {
#pragma unroll
      for (int i = 0; i < K / 256; ++i) {
        const int c = lane + 32 * i;
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = rdot_bf16(R.w[i], xr + (size_t)t * KPB + pk(c * 8), acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float a0 = warp_sum(acc[t]);
      if (lane == 0) {
        bf16* y = g.y + (size_t)t * g.ystride;
        const bf16 bb = __float2bfloat16_rn(a0);
        if (epi == EPI_STORE) {
          y[n] = bb;
        } else if (epi == EPI_COMBINE) {
          y[n] = bb;
          const float of = __bfloat162float(bb);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float m = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(injv[t][s], 4.0f)));
            p.Xout[(size_t)t * 8192 + s * 2048 + n] = __float2bfloat16_rn(__fadd_rn(xres[t][s], __fmul_rn(of, m)));
          }
        } else {  // EPI_ARGMAX
          y[n] = bb;
          const float v = __bfloat162float(bb);
          if (v > bv[t]) {
            bv[t] = v;
            bi[t] = n;
          }
        }
      }
    }
  }

  if (p.am_val) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (lane == 0) {
        red_v[t][warp] = bv[t];
        red_i[t][warp] = bi[t];
      }
    }
    __syncthreads();
    if (tid < T) {
      const int t = tid;
      float mv = red_v[t][0];
      int mi = red_i[t][0];
      for (int w = 1; w < 8; ++w)
        if (red_v[t][w] > mv || (red_v[t][w] == mv && red_i[t][w] < mi)) {
          mv = red_v[t][w];
          mi = red_i[t][w];
        }
      p.am_val[(size_t)t * p.am_stride + blockIdx.x] = mv;
      p.am_idx[(size_t)t * p.am_stride + blockIdx.x] = mi;
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------------- activation quantisation
// The MXFP8 qdq of the activations that the W8A8 GEMV prologue computed in every CTA (T x K values, the same ops), done once per row: one warp per
// 32-element group (rquant_rows) or per GDN head of 128 (rgnorm_rows: gated RMSNorm + qdq). dst = bf16 qdq values [T][K], consumed through RGemvParams.xq.
__global__ void __launch_bounds__(256) rquant_rows_kernel(const bf16* src, int xstride, bf16* dst, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = blockIdx.y;
  const int gg = blockIdx.x * 8 + warp;
  pdl_wait();
  pdl_trigger();
  if (gg * 32 >= K) return;
  const float v = ldbf(src + (size_t)t * xstride + gg * 32 + lane);
  uint8_t q, sb;
  dst[(size_t)t * K + gg * 32 + lane] = __float2bfloat16_rn(mxfp8_quant_lane(v, q, sb));
}

__global__ void __launch_bounds__(256) rgnorm_rows_kernel(const bf16* x, const bf16* z, int xstride, const bf16* gnorm_w, float eps, bf16* dst) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = blockIdx.y;
  const int h = blockIdx.x * 8 + warp;
  float nwv[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) nwv[q] = ldbf(gnorm_w + q * 32 + lane);
  pdl_wait();
  pdl_trigger();
  float xv[4], zv[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    xv[q] = ldbf(x + (size_t)t * xstride + h * 128 + q * 32 + lane);
    zv[q] = ldbf(z + (size_t)t * xstride + h * 128 + q * 32 + lane);
  }
  float ss = 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float v = xv[q] * xv[q];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    ss += v;  // warp partials in order, as block_sum<128>
  }
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.f), eps));
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float v = __fmul_rn(__fmul_rn(xv[q], r), nwv[q]);
    v = __fmul_rn(v, sigmoidf_(zv[q]));
    const bf16 yb = __float2bfloat16_rn(v);
    const float yf = __bfloat162float(yb);
    uint8_t qq, sb;
    dst[(size_t)t * 4096 + h * 128 + q * 32 + lane] = __float2bfloat16_rn(mxfp8_quant_lane(yf, qq, sb));
  }
}

int num_sms() {
  static int n = 0;
  if (!n) {
    if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) throw std::runtime_error("rgemv: device attribute");
  }
  return n;
}

template <int KK, int T>
size_t smem_bytes(bool nr, bool nq) {
  constexpr int K = KK > 4096 ? 4096 : KK;
  constexpr int KPB = K + K / 32 * 8;
  return (size_t)((nr ? 1 : 0) + (nq ? 1 : 0)) * T * KPB * sizeof(bf16);
}

template <int KK, int T>
int occupancy(bool nr, bool nq) {
  static int cached[4] = {0, 0, 0, 0};
  int& nb = cached[(nr ? 1 : 0) | (nq ? 2 : 0)];
  if (!nb) {
    const size_t smem = smem_bytes<KK, T>(nr, nq);
    // review 3 (q10 M4): the attribute only ever grows (a later, smaller combination used to lower it below an earlier, larger one: that launch would fail),
    // and a failed attempt (more than the device's opt-in limit) clears the error state instead of leaving it for the next unrelated CUDA call
    static size_t set_max = 0;
    cudaError_t e = cudaSuccess;
    if (smem > set_max) {
      e = cudaFuncSetAttribute(rgemv_kernel<KK, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)std::max<size_t>(smem, 1));
      if (e == cudaSuccess) set_max = smem;
      else cudaGetLastError();
    }
    if (e != cudaSuccess) nb = 1;
    else if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, rgemv_kernel<KK, T>, 256, smem) != cudaSuccess || nb < 1) {
      cudaGetLastError();
      nb = 1;
    }
  }
  return nb;
}

template <int KK, int T>
int launch(const RGemvParams& p, cudaStream_t s, int total) {
  bool nr = false, nq = false;
  for (int i = 0; i < p.nseg; ++i) (p.seg[i].aq ? nq : nr) = true;
  if (p.pro == PRO_GDNNORM || p.xq) nr = false, nq = true;
  const size_t smem = smem_bytes<KK, T>(nr, nq);
  const int nb = p.occ_cap > 0 ? std::min(p.occ_cap, occupancy<KK, T>(nr, nq)) : occupancy<KK, T>(nr, nq);
  const int warps = nb * num_sms() * 8;
  const int per_warp = std::max(1, (total + warps - 1) / warps);
  const int blocks = (total + 8 * per_warp - 1) / (8 * per_warp);
  if (p.am_val && blocks > p.am_stride) throw std::runtime_error("rgemv: too many argmax partials");
  RGemvParams pp = p;
  pp.pdl = g_pdl;
  launch_pdl(rgemv_kernel<KK, T>, dim3(blocks), dim3(256), smem, s, pp);
  return blocks;
}

template <int KK>
int launch_t(const RGemvParams& p, cudaStream_t s, int total) {
  switch (p.T) {
    case 1: return launch<KK, 1>(p, s, total);
    case 2: return launch<KK, 2>(p, s, total);
    case 3: return launch<KK, 3>(p, s, total);
    case 4: return launch<KK, 4>(p, s, total);
    case 5: return launch<KK, 5>(p, s, total);
    case 6: return launch<KK, 6>(p, s, total);
    case 7: return launch<KK, 7>(p, s, total);
    case 8: return launch<KK, 8>(p, s, total);
  }
  throw std::runtime_error("rgemv: T must be 1..8");
}

template <int KK, int T>
void warm_one() {
  for (int m = 0; m < 4; ++m) occupancy<KK, T>(m & 1, m & 2);
}
template <int KK>
void warm_k() {
  warm_one<KK, 1>();
  warm_one<KK, 2>();
  warm_one<KK, 3>();
  warm_one<KK, 4>();
  warm_one<KK, 5>();
  warm_one<KK, 6>();
  warm_one<KK, 7>();
  warm_one<KK, 8>();
}
#include "engine_q4m/screen_head_k.inc"  // SH2: the screening lm_head kernels (they share rdot_bf16 / warp_sum with rgemv_kernel)
}  // namespace

int rgemv(const RGemvParams& p, cudaStream_t s) {
  if (tc_rows_on()) {  // TC1
    int nb;
    if (tc_try_rgemv(p, s, &nb)) return nb;
  }
  if (p.T > 8) {  // TC2: at most 8 rows per CUDA-core launch (the drafter's rows of a 16-row cycle): consecutive chunks on offset pointers, each row's arithmetic is its own
    int nb = 0;
    for (int t0 = 0; t0 < p.T; t0 += 8) {
      RGemvParams c = p;
      c.T = std::min(8, p.T - t0);
      if (c.am_val) c.occ_cap = 1;  // review 4 (C3): one grid for every chunk, so that the argmax partials [0, nb) are all written (an 8-row chunk runs at 1 block per SM)
      if (c.x) c.x += (size_t)t0 * p.xstride;
      if (c.xq) c.xq += (size_t)t0 * p.xstride;
      if (c.z) c.z += (size_t)t0 * p.xstride;
      for (int i = 0; i < c.nseg; ++i)
        if (c.seg[i].y) c.seg[i].y += (size_t)t0 * p.seg[i].ystride;
      if (c.Xres) c.Xres += (size_t)t0 * 8192;
      if (c.Xout) c.Xout += (size_t)t0 * 8192;
      if (c.inj) c.inj += (size_t)t0 * 8;
      if (c.am_val) c.am_val += (size_t)t0 * p.am_stride;
      if (c.am_idx) c.am_idx += (size_t)t0 * p.am_stride;
      nb = rgemv(c, s);
    }
    return nb;
  }
  if (p.nseg < 1 || p.nseg > 4) throw std::runtime_error("rgemv: bad segment count");
  if (p.xq && (p.K != 4096 && p.K != 2048)) throw std::runtime_error("rgemv: xq needs K = 2048 or 4096");
  for (int i = 0; i < p.nseg; ++i) {
    if (p.xq && p.seg[i].fmt != GFMT_MXFP8) throw std::runtime_error("rgemv: pre-quantised activations feed MXFP8 segments only");
    if (p.seg[i].fmt == GFMT_BF16 && p.seg[i].aq) throw std::runtime_error("rgemv: BF16 segments take the raw activation (aq = 0)");
    if (p.seg[i].fmt == GFMT_MXFP8 && !p.seg[i].aq && !p.seg[i].a16) throw std::runtime_error("rgemv: MXFP8 segments are W8A8 (aq = 1) unless a16 (the drafter W8A16 copies)");
  }
  if (p.pro == PRO_GDNNORM && p.K != 4096) throw std::runtime_error("rgemv: PRO_GDNNORM needs K = 4096");
  const int total = p.row0[p.nseg];
  if (p.K == 2048) return launch_t<2048>(p, s, total);
  if (p.K == 4096) {
    bool bf = false;
    for (int i = 0; i < p.nseg; ++i) bf |= p.seg[i].fmt == GFMT_BF16;
    return bf ? launch_t<4097>(p, s, total) : launch_t<4096>(p, s, total);
  }
  throw std::runtime_error("rgemv: unsupported K");
}

void rquant_rows(const bf16* src, int xstride, bf16* dst, int T, int K, cudaStream_t s) {
  launch_pdl(rquant_rows_kernel, dim3((K / 32 + 7) / 8, T), dim3(256), 0, s, src, xstride, dst, K);
}
void rgnorm_rows(const bf16* x, const bf16* z, int xstride, const bf16* gnorm_w, float eps, bf16* dst, int T, cudaStream_t s) {
  launch_pdl(rgnorm_rows_kernel, dim3(4, T), dim3(256), 0, s, x, z, xstride, gnorm_w, eps, dst);
}

void rgemv_warm() {
  num_sms();
  warm_k<2048>();
  warm_k<4096>();
  warm_k<4097>();
}

#include "engine_q4m/screen_head_api.inc"  // SH2

}  // namespace q4m
