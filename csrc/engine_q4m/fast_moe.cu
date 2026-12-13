// Fused T=1 MoE for qwen4_moe: 256 experts, top-8, intermediate 512, BF16 shared expert.
//   moe_topk_kernel         1 block: softmax over the 256 bf16 router logits, top-8 (ties to the lowest id), renormalised, emitted in
//                           ascending expert id (the reference accumulates the experts in ascending id order).
//   moe_gate_up_kernel      grid 192 x 256 thr: 128 routed units (8 slots x 16 tiles of 32 intermediate rows: A4 quantisation of the block input
//                           with the expert's input scale, NVFP4 gate / up GEMV, silu * up, A4 requantisation of h) and 64 shared units (BF16
//                           gate / up, 8 rows each: the same bytes per block as a routed unit) in one launch.
//   moe_down_combine_kernel grid 256 x 256 thr: NVFP4 down GEMV of the 8 slots + the BF16 shared down, the ascending-id weighted sum, the shared
//                           gate and the hyperconnection combine -> next residual state.
// Operands are exactly those of the reference (ops_moe.cu / engine.cpp moe_dev): the A4 codes come from nvfp4_quant_group_codes with
// gs = (float)(1 / input_scale), expert weights are e2m1 * e4m3 with the scalar `alpha = weight_scale_2 * input_scale` applied after the fp32 sum
// (host-computed per expert, FastCtx::qs). Only the summation order of the fp32 dot products differs from the mma / emulation reference.
#include "engine_q4m/fast.hpp"
#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/tc_rows_dispatch.hpp"  // TC1

namespace q4m {
namespace {
constexpr int NSL = TOPK + 1;     // 8 routed slots + the shared expert
constexpr int XPAD = H + H / 32 * 4;
constexpr int HQS = INTER / 32 * 36;  // padded floats per slot row in the down kernel's smem (chunk stride 36)

__global__ void __launch_bounds__(256) moe_topk_kernel(const bf16* rlog, int32_t* ids, float* wts) {
  __shared__ float red[32];
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ int sel_i[TOPK];
  __shared__ float sel_v[TOPK];
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  pdl_wait();
  const float l = b2f_(rlog[e]);
  const float m = block_max<256>(l, red);
  const float ex = expf(__fsub_rn(l, m));
  const float sum = block_sum<256>(ex, red);
  float cur = __fdiv_rn(ex, sum);
  if (!(cur >= 0.f)) cur = -1.f;  // review 4 (H16): NaN logits select 8 distinct experts (finite softmax values are >= 0: unchanged)
  pdl_trigger();
  for (int r = 0; r < TOPK; ++r) {
    float bv = cur;
    int bi = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      wv[warp] = bv;
      wi[warp] = bi;
    }
    __syncthreads();
    float b = wv[0];
    int i = wi[0];
#pragma unroll
    for (int w = 1; w < 8; ++w)
      if (wv[w] > b || (wv[w] == b && wi[w] < i)) {
        b = wv[w];
        i = wi[w];
      }
    if (e == 0) {
      sel_i[r] = i;
      sel_v[r] = b;
    }
    if (e == i) cur = -2.f;
    __syncthreads();
  }
  if (e == 0) {
    float tot = 0.f;
    for (int r = 0; r < TOPK; ++r) tot = __fadd_rn(tot, sel_v[r]);
    float w[TOPK];
    int id[TOPK];
    for (int r = 0; r < TOPK; ++r) {
      w[r] = __fdiv_rn(sel_v[r], tot);
      id[r] = sel_i[r];
    }
    for (int x = 1; x < TOPK; ++x) {  // ascending expert id (insertion sort)
      const int ki = id[x];
      const float kw = w[x];
      int y = x - 1;
      while (y >= 0 && id[y] > ki) {
        id[y + 1] = id[y];
        w[y + 1] = w[y];
        --y;
      }
      id[y + 1] = ki;
      w[y + 1] = kw;
    }
    for (int r = 0; r < TOPK; ++r) {
      ids[r] = id[r];
      wts[r] = w[r];
    }
  }
}

struct PairRegs {
  uint4 g[2], u[2];
  uint32_t sg[2], su[2];
};
__device__ __forceinline__ void ld_pair(PairRegs& P, const uint8_t* w13e, const uint8_t* s13e, int i, int lane) {
  const uint8_t* gr = w13e + (size_t)i * 1024;
  const uint8_t* ur = w13e + (size_t)(INTER + i) * 1024;
  const uint8_t* gs = s13e + (size_t)i * 128;
  const uint8_t* us = s13e + (size_t)(INTER + i) * 128;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int c = lane + 32 * k;
    P.g[k] = ldg16(gr + c * 16);
    P.sg[k] = ldg_u16(gs + c * 2);
    P.u[k] = ldg16(ur + c * 16);
    P.su[k] = ldg_u16(us + c * 2);
  }
}

// Persistent grid, one wave (2 blocks per SM): 64 routed blocks (8 slots x 8 parts of 64 intermediate rows, 8 per warp, weights of the next pairs in
// flight while the current one is computed) and 32 shared blocks (16 rows each, 2 per warp): the same bytes (about 144 KB) per block. h is stored
// as the bf16-rounded value; the A4 requantisation of the routed h happens in the down kernel's smem fill (the quantiser needs groups of 16 rows
// that live in different warps here).
__global__ void __launch_bounds__(256, 2) moe_gate_up_kernel(const MoeFastArgs a) {
  __shared__ __align__(16) float xf[XPAD];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (blockIdx.x < TOPK * 8) {
    const int slot = blockIdx.x >> 3, part = blockIdx.x & 7;
    pdl_wait();  // the expert ids (moe_topk) decide which weights to read
    const int e = a.ids[slot];
    const float gs1 = a.qs[e * 4 + 0], alpha1 = a.qs[e * 4 + 1];
    const uint8_t* w13e = a.w13 + (size_t)e * (2 * INTER) * (H / 2);
    const uint8_t* s13e = a.s13 + (size_t)e * (2 * INTER) * (H / 16);
    const int i0 = part * 64 + warp * 8;
    PairRegs R[3];
    ld_pair(R[0], w13e, s13e, i0 + 0, lane);
    ld_pair(R[1], w13e, s13e, i0 + 1, lane);
    ld_pair(R[2], w13e, s13e, i0 + 2, lane);
    if (tid < H / 16) {  // A4 quantisation of the block input: codes + e4m3 block scale, decoded to the exact dequantised floats
      float v[16];
      const uint4 p0 = *reinterpret_cast<const uint4*>(a.bi + tid * 16);
      const uint4 p1 = *reinterpret_cast<const uint4*>(a.bi + tid * 16 + 8);
      const uint32_t pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[2 * i] = __uint_as_float(pw[i] << 16);
        v[2 * i + 1] = __uint_as_float(pw[i] & 0xffff0000u);
      }
      uint32_t packed[2];
      uint8_t sb;
      nvfp4_quant_group_codes(v, gs1, packed, sb);
      const float sa = e4m3_to_f32(sb);
#pragma unroll
      for (int j = 0; j < 16; ++j) xf[padk(tid * 16 + j)] = __fmul_rn(e2m1_to_f32((packed[j >> 3] >> (4 * (j & 7))) & 15u), sa);
    }
    __syncthreads();
    pdl_trigger();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const PairRegs& P = R[k % 3];
      float ag = 0.f, au = 0.f;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int c = lane + 32 * q;
        ag = dot_nvfp4_chunk(P.g[q], P.sg[q], xf + c * 36, ag);
        au = dot_nvfp4_chunk(P.u[q], P.su[q], xf + c * 36, au);
      }
      const float g = bf16r(__fmul_rn(warp_sum(ag), alpha1)), u = bf16r(__fmul_rn(warp_sum(au), alpha1));
      if (lane == 0) a.hq[(size_t)slot * INTER + i0 + k] = bf16r(__fmul_rn(siluf_(g), u));
      if (k + 3 < 8) ld_pair(R[k % 3], w13e, s13e, i0 + k + 3, lane);
    }
  } else {  // shared expert, BF16: 16 intermediate rows per block, two per warp
    const int i0 = (blockIdx.x - TOPK * 8) * 16 + warp * 2;
    uint4 gw0[8], uw[8], gw1[8];
    const bf16* g0 = a.shg_w + (size_t)i0 * H;
    const bf16* g1 = a.shg_w + (size_t)(i0 + 1) * H;
    const bf16* u0 = a.shu_w + (size_t)i0 * H;
    const bf16* u1 = a.shu_w + (size_t)(i0 + 1) * H;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      gw0[k] = ldg16(g0 + (size_t)(lane + 32 * k) * 8);
      uw[k] = ldg16(u0 + (size_t)(lane + 32 * k) * 8);
      gw1[k] = ldg16(g1 + (size_t)(lane + 32 * k) * 8);
    }
    pdl_wait();
    for (int k = tid; k < H; k += 256) xf[padk(k)] = ldbf(a.bi + k);
    __syncthreads();
    pdl_trigger();
    float ag = 0.f, au = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c = lane + 32 * k;
      ag = dot_bf16_chunk(gw0[k], xf + padk(c * 8), ag);
      au = dot_bf16_chunk(uw[k], xf + padk(c * 8), au);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) uw[k] = ldg16(u1 + (size_t)(lane + 32 * k) * 8);
    {
      const float g = bf16r(warp_sum(ag)), u = bf16r(warp_sum(au));
      if (lane == 0) a.hq[(size_t)TOPK * INTER + i0] = bf16r(__fmul_rn(bf16r(siluf_(g)), u));
    }
    ag = 0.f;
    au = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c = lane + 32 * k;
      ag = dot_bf16_chunk(gw1[k], xf + padk(c * 8), ag);
      au = dot_bf16_chunk(uw[k], xf + padk(c * 8), au);
    }
    const float g = bf16r(warp_sum(ag)), u = bf16r(warp_sum(au));
    if (lane == 0) a.hq[(size_t)TOPK * INTER + i0 + 1] = bf16r(__fmul_rn(bf16r(siluf_(g)), u));
  }
}

// Persistent grid (one wave, 2 blocks per SM): every warp owns rows r = gw, gw + nw, ... and keeps the weights of its next row in flight while it
// computes the current one, so (almost) all of the 6.8 MB are requested at kernel start instead of in two scheduling waves.
struct DownRow {
  uint4 w2v[4];
  uint32_t s2v[4];
  uint4 shv[2];
};
__global__ void __launch_bounds__(256, 2) moe_down_combine_kernel(const MoeFastArgs a) {
  __shared__ __align__(16) float hs[NSL * HQS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, c = lane & 15;
  const int gw = blockIdx.x * 8 + warp, nw = gridDim.x * 8;
  int e[4];
  float al2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {  // ids come from the top-k kernel, two kernels back (PDL rule: weights before the wait)
    e[j] = a.ids[2 * j + half];
    al2[j] = a.qs[e[j] * 4 + 3];
  }
  auto load = [&](DownRow& R, int r) {
    if (r >= H) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      R.w2v[j] = ldg16(a.w2 + ((size_t)e[j] * H + r) * (INTER / 2) + c * 16);
      R.s2v[j] = ldg_u16(a.s2 + ((size_t)e[j] * H + r) * (INTER / 16) + c * 2);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) R.shv[k] = ldg16(a.shd_w + (size_t)r * INTER + (size_t)(lane + 32 * k) * 8);
  };
  DownRow cur, nxt;
  load(cur, gw);
  load(nxt, gw + nw);
  pdl_wait();  // hq (moe_gate_up), wts, rlog, Xm, inj are producer outputs
  {  // routed slots: A4 requantisation of h (groups of 16, the expert's down input scale); the shared slot is copied as it is
    const int sl = tid >> 5, g = tid & 31;
    float v[16];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 t = *reinterpret_cast<const float4*>(a.hq + (size_t)sl * INTER + g * 16 + 4 * q);
      v[4 * q] = t.x;
      v[4 * q + 1] = t.y;
      v[4 * q + 2] = t.z;
      v[4 * q + 3] = t.w;
    }
    uint32_t packed[2];
    uint8_t sb;
    nvfp4_quant_group_codes(v, a.qs[a.ids[sl] * 4 + 2], packed, sb);
    const float sa = e4m3_to_f32(sb);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int k = g * 16 + j;
      hs[sl * HQS + (k >> 5) * 36 + (k & 31)] = __fmul_rn(e2m1_to_f32((packed[j >> 3] >> (4 * (j & 7))) & 15u), sa);
    }
    if (tid < INTER / 4) {
      const int k = tid * 4;
      *reinterpret_cast<float4*>(hs + TOPK * HQS + (k >> 5) * 36 + (k & 31)) = reinterpret_cast<const float4*>(a.hq + (size_t)TOPK * INTER)[tid];
    }
  }
  __syncthreads();
  pdl_trigger();
  for (int r = gw; r < H; r += nw) {
    float y[TOPK];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float acc = dot_nvfp4_chunk(cur.w2v[j], cur.s2v[j], hs + (2 * j + half) * HQS + c * 36, 0.f);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
      const float yv = bf16r(__fmul_rn(acc, al2[j]));
      y[2 * j] = __shfl_sync(0xffffffffu, yv, 0);
      y[2 * j + 1] = __shfl_sync(0xffffffffu, yv, 16);
    }
    float ash = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int cc = lane + 32 * k;  // 8 bf16 per chunk: smem offset in the padded slot row
      ash = dot_bf16_chunk(cur.shv[k], hs + TOPK * HQS + (cc >> 2) * 36 + (cc & 3) * 8, ash);
    }
    const float ysh = bf16r(warp_sum(ash));
    if (lane == 0) {
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < TOPK; ++j) acc = __fadd_rn(acc, __fmul_rn(y[j], a.wts[j]));  // ascending expert id
      const float routed = bf16r(acc);
      const float sg = sigmoidf_(ldbf(a.rlog + NE));
      const float o = __fadd_rn(routed, __fmul_rn(sg, ysh));
      if (a.dbg_shared) a.dbg_shared[r] = __float2bfloat16_rn(ysh);
      if (a.dbg_routed) a.dbg_routed[r] = __float2bfloat16_rn(routed);
      if (a.moe_out) a.moe_out[r] = __float2bfloat16_rn(o);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float m = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ldbf(a.inj + s), 4.0f)));
        a.Xout[s * H + r] = __float2bfloat16_rn(__fadd_rn(ldbf(a.Xm + s * H + r), __fmul_rn(o, m)));
      }
    }
    cur = nxt;
    load(nxt, r + 2 * nw);
  }
}
}  // namespace

void moe_topk(const bf16* rlog, int32_t* ids, float* wts, cudaStream_t s) { launch_pdl(moe_topk_kernel, dim3(1), dim3(256), 0, s, rlog, ids, wts); }
void moe_gate_up(const MoeFastArgs& a, cudaStream_t s) {
  if (tc_rows_on() && tc_try_moe_gate_up(a, s)) return;  // TC1
  launch_pdl(moe_gate_up_kernel, dim3(TOPK * 8 + 32), dim3(256), 0, s, a); }
void moe_down_combine(const MoeFastArgs& a, cudaStream_t s) {
  if (tc_rows_on() && tc_try_moe_down(a, s)) return;  // TC1
  static int sms = 0;
  if (!sms && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) sms = 48;
  launch_pdl(moe_down_combine_kernel, dim3(2 * sms), dim3(256), 0, s, a);
}

}  // namespace q4m
