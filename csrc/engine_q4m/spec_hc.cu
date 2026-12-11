// Multi-row hyperconnection mix (copy of fast_hc.cu with the row index on blockIdx.z): row t of every output is bitwise the T = 1 kernel's.
#include <stdexcept>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/tc_rows_dispatch.hpp"  // TC1

namespace q4m {
namespace {
constexpr int KX = H4, NR = LOWRANK + 4, NLOW = LOWRANK;

// Weights once, T rows: every block keeps its weight rows in registers and walks the T rows (per row exactly the T = 1 arithmetic).
__global__ void __launch_bounds__(256) rhc_down_kernel(const RHcArgs a) {
  __shared__ float red[32];
  __shared__ __align__(16) float xn[H + H / 32 * 4];
  const int s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nrows = a.inject ? NR : NLOW;
  const int n = blockIdx.x * 8 + warp;
  const bool act = n < nrows;
  uint4 wv[8];
  float nwv[8];
  if (act) {
    const bool inj = n >= NLOW;
    const int r = inj ? n - NLOW : n;
    const bf16* row = (inj ? a.inject : a.down) + (size_t)r * KX + s * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = ldg16(row + (size_t)(lane + 32 * i) * 8);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) nwv[i] = a.norm_w[s * H + tid + 256 * i];
  pdl_wait();
  pdl_trigger();
  float xn_[8];  // the next row's activations are requested while the current row is reduced
#pragma unroll
  for (int i = 0; i < 8; ++i) xn_[i] = ldbf(a.X + s * H + tid + 256 * i);
  for (int t = 0; t < a.T; ++t) {
    float xv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = xn_[i];
    if (t + 1 < a.T) {
      const bf16* xs = a.X + (size_t)(t + 1) * H4 + s * H;
#pragma unroll
      for (int i = 0; i < 8; ++i) xn_[i] = ldbf(xs + tid + 256 * i);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += xv[i] * xv[i];
    ss = block_sum<256>(ss, red);
    const float rr = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float)H), a.eps));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int h = tid + 256 * i;
      float y = __fmul_rn(xv[i], rr);
      y = __fadd_rn(y, __fmul_rn(y, nwv[i]));
      xn[padk(h)] = __bfloat162float(__float2bfloat16_rn(y));
    }
    if (blockIdx.x == 0 && tid == 0) a.rr[t * 4 + s] = rr;
    __syncthreads();
    if (act) {
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc = dot_bf16_chunk(wv[i], xn + padk((lane + 32 * i) * 8), acc);
      acc = warp_sum(acc);
      if (lane == 0) a.part[(size_t)t * 4 * NR + s * NR + n] = acc;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) rhc_up_mix_kernel(const RHcArgs a) {
  __shared__ __align__(16) float lr[NLOW];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int grp = lane >> 3, sub = lane & 7;
  const int h0 = blockIdx.x * 16 + warp * 2;
  uint4 wv[2][4];
  float nw[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const bf16* row = a.up + (size_t)(grp * H + h0 + i) * NLOW;
#pragma unroll
    for (int j = 0; j < 4; ++j) wv[i][j] = ldg16(row + (size_t)(sub + 8 * j) * 8);
    nw[i] = a.norm_w[grp * H + h0 + i];
  }
  pdl_wait();
  pdl_trigger();
  for (int t = 0; t < a.T; ++t) {
    const float rrg = a.rr[t * 4 + grp];
    float xv[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) xv[i] = ldbf(a.X + (size_t)t * H4 + grp * H + h0 + i);
    float pt[4];
    const float* part = a.part + (size_t)t * 4 * NR;
#pragma unroll
    for (int s = 0; s < 4; ++s) pt[s] = part[s * NR + tid];
    float pinj[4] = {0.f, 0.f, 0.f, 0.f};
    if (a.inj && blockIdx.x == 0 && tid < 4) {
#pragma unroll
      for (int s = 0; s < 4; ++s) pinj[s] = part[s * NR + NLOW + tid];
    }
    {
      float d = 0.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) d += pt[s];
      d = bf16r(d);
      lr[tid] = bf16r(siluf_(__fdiv_rn(d, 4.0f)));
    }
    if (a.inj && blockIdx.x == 0 && tid < 4) {
      float d = 0.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) d += pinj[s];
      a.inj[t * 8 + tid] = __float2bfloat16_rn(d);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc = dot_bf16_chunk(wv[i][j], lr + (sub + 8 * j) * 8, acc);
      acc += __shfl_xor_sync(0xffffffffu, acc, 4);
      acc += __shfl_xor_sync(0xffffffffu, acc, 2);
      acc += __shfl_xor_sync(0xffffffffu, acc, 1);
      const float sgm = sigmoidf_(bf16r(acc));
      float y = __fmul_rn(xv[i], rrg);
      y = __fadd_rn(y, __fmul_rn(y, nw[i]));
      const float xnv = bf16r(y);
      float o = 0.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float sg = __shfl_sync(0xffffffffu, sgm, 8 * s);
        const float xs = __shfl_sync(0xffffffffu, xnv, 8 * s);
        o += __fmul_rn(sg, xs);
      }
      if (lane == 0) {
        const bf16 bo = __float2bfloat16_rn(__fdiv_rn(o, (float)S));
        a.bi[(size_t)t * H + h0 + i] = bo;
        if (a.bi2) a.bi2[(size_t)t * H + h0 + i] = bo;
      }
    }
    __syncthreads();
  }
}
}  // namespace

namespace {
// TC2: the CUDA-core kernels take at most 8 rows. Above that (only the drafter's rows of a 16-row batched cycle with DGXI_TC_ROWS=1) the rows run as
// consecutive launches of <= 8 rows on offset pointers; every row's arithmetic is its own, so a row's result does not depend on the chunking.
RHcArgs hc_chunk8(const RHcArgs& a, int t0) {
  RHcArgs c = a;
  c.T = std::min(8, a.T - t0);
  c.X += (size_t)t0 * H4;
  c.part += (size_t)t0 * 4 * (LOWRANK + 4);
  c.rr += (size_t)t0 * 4;
  c.bi += (size_t)t0 * H;
  if (c.bi2) c.bi2 += (size_t)t0 * H;
  if (c.inj) c.inj += (size_t)t0 * 8;
  return c;
}
}  // namespace

void rhc_down(const RHcArgs& a, cudaStream_t s) {
  if (tc_rows_on() && tc_try_rhc_down(a, s)) return;  // TC1
  if (a.T > 8) {
    for (int t0 = 0; t0 < a.T; t0 += 8) rhc_down(hc_chunk8(a, t0), s);
    return;
  }
  const int nrows = a.inject ? NR : NLOW;
  launch_pdl(rhc_down_kernel, dim3((nrows + 7) / 8, 4), dim3(256), 0, s, a);
}
void rhc_up_mix(const RHcArgs& a, cudaStream_t s) {
  if (tc_rows_on() && tc_try_rhc_up(a, s)) return;  // TC1
  if (a.T > 8) {
    for (int t0 = 0; t0 < a.T; t0 += 8) rhc_up_mix(hc_chunk8(a, t0), s);
    return;
  }
  launch_pdl(rhc_up_mix_kernel, dim3(H / 16), dim3(256), 0, s, a);
}

}  // namespace q4m
