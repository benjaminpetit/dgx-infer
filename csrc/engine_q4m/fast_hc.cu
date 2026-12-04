// Fused T=1 hyperconnection mix for qwen4_moe, two launches (all HC weights are BF16 here).
//   hc_down_kernel    grid (ceil(R/8), 4), R = 260 (256 for the final mixer): per stream s, hc_norm of X[s] (bitwise the reference
//                     rms_kernel: same per-thread order and block_sum<256>), then the stream's 2048-wide K slice of the low-rank
//                     down / inject dot products -> part[s][n] (split-K over the 4 streams, reduced in fixed order later).
//   hc_up_mix_kernel  grid 128 x 256 thr (16 h per block): d = bf16(sum_s part), lowrank = bf16(silu(d / 4)), the up rows s*2048+h,
//                     gate = bf16(sum), block_input[h] = bf16(sum_s sigmoid(gate_s) * xn_s / 4) in stream order (reference hc_block).
// Products are bf16 x bf16 as in the reference gemm; only the summation order of the 8192- / 256-long dots differs.
#include <stdexcept>
#include <string>

#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/tc_rows_dispatch.hpp"  // TC1

namespace q4m {
namespace {
constexpr int KX = H4, NR = LOWRANK + 4, NLOW = LOWRANK;

__global__ void __launch_bounds__(256) hc_down_kernel(const HcFastArgs a) {
  __shared__ float red[32];
  __shared__ __align__(16) float xn[H + H / 32 * 4];
  const int s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nrows = a.inject ? NR : NLOW;
  const int n = blockIdx.x * 8 + warp;
  const bool act = n < nrows;

  // PDL rule: weights and norm_w (not produced by the previous kernel) before griddepcontrol.wait, X after it.
  uint4 wv[8];
  float xv[8], nwv[8];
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
  const bf16* xs = a.X + s * H;
#pragma unroll
  for (int i = 0; i < 8; ++i) xv[i] = ldbf(xs + tid + 256 * i);
  pdl_trigger();

  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += xv[i] * xv[i];  // exactly rms_kernel: thread t sums h = t, t+256, ...
  ss = block_sum<256>(ss, red);
  const float rr = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float)H), a.eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int h = tid + 256 * i;
    float y = __fmul_rn(xv[i], rr);
    y = __fadd_rn(y, __fmul_rn(y, nwv[i]));
    const bf16 xb = __float2bfloat16_rn(y);
    xn[padk(h)] = __bfloat162float(xb);
    if (a.dbg_xn && blockIdx.x == 0) a.dbg_xn[s * H + h] = xb;
  }
  if (blockIdx.x == 0 && tid == 0) a.rr[s] = rr;
  __syncthreads();
  if (!act) return;
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) acc = dot_bf16_chunk(wv[i], xn + padk((lane + 32 * i) * 8), acc);
  acc = warp_sum(acc);
  if (lane == 0) a.part[s * NR + n] = acc;
}

__global__ void __launch_bounds__(256) hc_up_mix_kernel(const HcFastArgs a) {
  __shared__ __align__(16) float lr[NLOW];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int grp = lane >> 3, sub = lane & 7;  // 8 lanes per (stream) row: 32 chunks of 8 bf16 per 512 B row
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
  const float rrg = a.rr[grp];
  float xv[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) xv[i] = ldbf(a.X + grp * H + h0 + i);
  float pt[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) pt[s] = a.part[s * NR + tid];
  float pinj[4] = {0.f, 0.f, 0.f, 0.f};
  if (a.inj && blockIdx.x == 0 && tid < 4) {
#pragma unroll
    for (int s = 0; s < 4; ++s) pinj[s] = a.part[s * NR + NLOW + tid];
  }
  pdl_trigger();

  {  // fixed-order split-K reduction, then the reference hc_silu_low
    float d = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) d += pt[s];
    d = bf16r(d);
    const float l = bf16r(siluf_(__fdiv_rn(d, 4.0f)));
    lr[tid] = l;
    if (a.dbg_lowrank && blockIdx.x == 0) a.dbg_lowrank[tid] = __float2bfloat16_rn(l);
  }
  if (a.inj && blockIdx.x == 0 && tid < 4) {
    float d = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) d += pinj[s];
    a.inj[tid] = __float2bfloat16_rn(d);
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
    const float sgm = sigmoidf_(bf16r(acc));  // gate = bf16(sum) of this lane group's stream
    float y = __fmul_rn(xv[i], rrg);
    y = __fadd_rn(y, __fmul_rn(y, nw[i]));
    const float xnv = bf16r(y);
    float o = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {  // stream order, as the reference hc_block_kernel
      const float sg = __shfl_sync(0xffffffffu, sgm, 8 * s);
      const float xs = __shfl_sync(0xffffffffu, xnv, 8 * s);
      o += __fmul_rn(sg, xs);
    }
    if (lane == 0) a.bi[h0 + i] = __float2bfloat16_rn(__fdiv_rn(o, (float)S));
  }
}
}  // namespace

void hc_down(const HcFastArgs& a, cudaStream_t s) {
  if (tc_rows_on() && tc_try_hc_down(a, s)) return;  // TC1
  const int nrows = a.inject ? NR : NLOW;
  launch_pdl(hc_down_kernel, dim3((nrows + 7) / 8, 4), dim3(256), 0, s, a);
}
void hc_up_mix(const HcFastArgs& a, cudaStream_t s) {
  if (tc_rows_on() && tc_try_hc_up(a, s)) return;  // TC1
  launch_pdl(hc_up_mix_kernel, dim3(H / 16), dim3(256), 0, s, a); }

}  // namespace q4m
