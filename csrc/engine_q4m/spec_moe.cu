// Multi-row union MoE for qwen4_moe (verify pass and MTP drafter), specialised from fast_moe.cu. T rows route independently (top-8 of 256, ascending
// ids); the union of the selected experts is read once and every row that selected an expert is multiplied against it, so the weight traffic is
// that of the union, not of T rows.
//   rmoe_topk          one block per row: softmax + top-8 (the T = 1 kernel); the last block to finish builds the union (unique experts in order of
//                      first appearance, the mask of the rows that chose each and the slot = rank in the row's ascending list) with 64 threads
//   rmoe_gate_up       routed units (expert x part) and the BF16 shared expert; per (row, slot) h = bf16(silu(g) * u), stored as bf16 (exact)
//   rmoe_down_combine  prologue: h -> the down-GEMV input (NVFP4 experts: A4 quantisation, decoded, exact in bf16; BF16 experts: copy) into smem;
//                      then per output row: every unique expert's down dot for every row that chose it, then per row the ascending-slot weighted sum,
//                      the shared expert, the shared gate and the hyperconnection combine -> next residual state
// Rows are independent: nothing here assumes the T rows belong to one sequence (T <= 8: the union mask is a 32-bit row bitmap, slots are per (expert, row)).
// Per row, with NVFP4 experts, every product and reduction is that of the T = 1 kernels (bitwise equal); the smem activations are the same
// values stored as bf16 (A4-decoded values and bf16 activations are exactly representable).
#include <cstdio>
#include <map>
#include <tuple>
#include <utility>
#include <stdexcept>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/spec.hpp"
#include "engine_q4m/tc_rows_dispatch.hpp"  // TC1

namespace q4m {
namespace {
constexpr int NSL = TOPK + 1;
constexpr int XPB = H + H / 32 * 8;           // padded bf16 activation row (2560)
constexpr int HQB = INTER + INTER / 32 * 8;   // padded bf16 intermediate row (576)

__device__ __forceinline__ int pb(int k) { return k + (k >> 5) * 8; }
// h (silu(g) * u rounded to bf16) is stored as bf16: the same value as the former f32 copy, half the bytes (a.hq is a float buffer of 2x the size)
__device__ __forceinline__ bf16* hqb(const RMoeArgs& a) { return reinterpret_cast<bf16*>(a.hq); }
__device__ __forceinline__ float lo_(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// 32 k of NVFP4 weights against 32 smem bf16 (the A4-decoded activation); same order and expressions as dot_nvfp4_chunk
__device__ __forceinline__ float dnb(uint4 w, uint32_t sc2, const bf16* xp, float acc) {
  const float s[2] = {e4m3_to_f32((uint8_t)(sc2 & 0xff)), e4m3_to_f32((uint8_t)(sc2 >> 8))};
  const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    const float sc = s[wi >> 1];
    const uint4 x = *reinterpret_cast<const uint4*>(xp + 8 * wi);
    const float xv[8] = {lo_(x.x), hi_(x.x), lo_(x.y), hi_(x.y), lo_(x.z), hi_(x.z), lo_(x.w), hi_(x.w)};
#pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf(xv[j], e2m1_fast((words[wi] >> (4 * j)) & 15u) * sc, acc);
  }
  return acc;
}
// 8 k of BF16 weights against 8 smem bf16 (same order as dot_bf16_chunk)
__device__ __forceinline__ float dbf(uint4 w, const bf16* xp, float acc) {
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

// ------------------------------------------------------------------------------------------------------------------------- top-k / union
__global__ void __launch_bounds__(256) rmoe_topk_kernel(const bf16* rlog_all, int32_t* ids_all, float* wts_all, int T, int32_t* u_exp, uint32_t* u_mask,
                                                        int8_t* u_slot, int32_t* n_u) {
  __shared__ float red[32];
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ int sel_i[TOPK];
  __shared__ float sel_v[TOPK];
  __shared__ int s_last;
  __shared__ int s_ids[128];  // TC2: up to 16 rows x 8 (the old kernels see T <= 8)
  __shared__ int s_first[128];
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5, t = blockIdx.x;
  const bf16* rlog = rlog_all + (size_t)t * 264;
  int32_t* ids = ids_all + t * 8;
  float* wts = wts_all + t * 8;
  pdl_wait();
  const float l = b2f_(rlog[e]);
  const float m = block_max<256>(l, red);
  const float ex = expf(__fsub_rn(l, m));
  const float sum = block_sum<256>(ex, red);
  float cur = __fdiv_rn(ex, sum);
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
    for (int x = 1; x < TOPK; ++x) {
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
    // arrival counter n_u[1] (zero at allocation, reset by the last block): the last block to finish owns the union of all T rows
    __threadfence();
    s_last = atomicAdd(reinterpret_cast<unsigned*>(n_u + 1), 1u) == (unsigned)T - 1;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  // union in order of first appearance (row-major, ascending slot), identical to the sequential scan: entry k = t * 8 + j is the first of its expert
  // iff no earlier entry has the same id; its union index is the number of first entries before it
  const int n = T * TOPK;
  if (e < n) s_ids[e] = __ldcg(ids_all + e);
  __syncthreads();
  if (e < n) {
    bool first = true;
    for (int k = 0; k < e; ++k)
      if (s_ids[k] == s_ids[e]) {
        first = false;
        break;
      }
    s_first[e] = first;
  }
  __syncthreads();
  if (e < n && s_first[e]) {
    int u = 0;
    for (int k = 0; k < e; ++k) u += s_first[k];
    const int ex = s_ids[e];
    uint32_t m = 0;
    for (int k = e; k < n; ++k)
      if (s_ids[k] == ex) {
        m |= 1u << (k >> 3);
        u_slot[u * (T > 8 ? 16 : 8) + (k >> 3)] = (int8_t)(k & 7);
      }
    u_exp[u] = ex;
    u_mask[u] = m;
  }
  if (e == 0) {
    int tot = 0;
    for (int k = 0; k < n; ++k) tot += s_first[k];
    *n_u = tot;
    n_u[1] = 0;
  }
}

// ------------------------------------------------------------------------------------------------------------------------- gate / up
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

template <bool BFE, int TT, bool W4 = false>  // W4 (with BFE): the drafter's NVFP4 weight-only experts (W4A16, DQ)
__global__ void __launch_bounds__(256, (BFE && !W4) ? 1 : 2) rmoe_gate_up_kernel(const RMoeArgs a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* xf = reinterpret_cast<bf16*>(smem_raw);  // [TT][XPB]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int PARTS = 16;  // 32 intermediate rows per routed block (4 per warp)
  const int nrouted = TT * TOPK * PARTS;
  if ((int)blockIdx.x < nrouted) {
    const int u = blockIdx.x / PARTS, part = blockIdx.x % PARTS;
    pdl_wait();
    if (u >= *a.n_u) return;
    const int e = a.u_exp[u];
    const uint32_t mask = a.u_mask[u];
    const int i0 = part * 32 + warp * 4;
    if (!BFE) {
      const float gs1 = a.qs[e * 4 + 0], alpha1 = a.qs[e * 4 + 1];
      const uint8_t* w13e = a.w13 + (size_t)e * (2 * INTER) * (H / 2);
      const uint8_t* s13e = a.s13 + (size_t)e * (2 * INTER) * (H / 16);
      PairRegs R[3];
      ld_pair(R[0], w13e, s13e, i0 + 0, lane);
      ld_pair(R[1], w13e, s13e, i0 + 1, lane);
      ld_pair(R[2], w13e, s13e, i0 + 2, lane);
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        if (!((mask >> t) & 1u) || tid >= H / 16) continue;
        float v[16];
        const uint4 p0 = *reinterpret_cast<const uint4*>(a.bi + (size_t)t * H + tid * 16);
        const uint4 p1 = *reinterpret_cast<const uint4*>(a.bi + (size_t)t * H + tid * 16 + 8);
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
        for (int j = 0; j < 16; ++j)
          xf[(size_t)t * XPB + pb(tid * 16 + j)] = __float2bfloat16_rn(__fmul_rn(e2m1_to_f32((packed[j >> 3] >> (4 * (j & 7))) & 15u), sa));
      }
      __syncthreads();
      pdl_trigger();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const PairRegs& P = R[k % 3];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
          if (!((mask >> t) & 1u)) continue;
          float ag = 0.f, au = 0.f;
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int c = lane + 32 * q;
            ag = dnb(P.g[q], P.sg[q], xf + (size_t)t * XPB + c * 40, ag);
            au = dnb(P.u[q], P.su[q], xf + (size_t)t * XPB + c * 40, au);
          }
          const float g = bf16r(__fmul_rn(warp_sum(ag), alpha1)), uu = bf16r(__fmul_rn(warp_sum(au), alpha1));
          if (lane == 0) hqb(a)[((size_t)t * NSL + a.u_slot[u * 8 + t]) * INTER + i0 + k] = __float2bfloat16_rn(__fmul_rn(siluf_(g), uu));
        }
        if (k == 0) ld_pair(R[0], w13e, s13e, i0 + 3, lane);
      }
    } else if constexpr (W4) {
      // DQ: NVFP4 weight-only drafter experts (per-expert global scale qs[e * 4 + 1], block scales e4m3 per 16 k), bf16 activations
      const float alpha1 = a.qs[e * 4 + 1];
      const uint8_t* w13e = a.w13 + (size_t)e * (2 * INTER) * (H / 2);
      const uint8_t* s13e = a.s13 + (size_t)e * (2 * INTER) * (H / 16);
      PairRegs R[3];
      ld_pair(R[0], w13e, s13e, i0 + 0, lane);
      ld_pair(R[1], w13e, s13e, i0 + 1, lane);
      ld_pair(R[2], w13e, s13e, i0 + 2, lane);
      for (int idx = tid; idx < TT * (H / 8); idx += 256) {
        const int t = idx / (H / 8), q = idx % (H / 8);
        *reinterpret_cast<uint4*>(xf + (size_t)t * XPB + pb(q * 8)) = *reinterpret_cast<const uint4*>(a.bi + (size_t)t * H + q * 8);
      }
      __syncthreads();
      pdl_trigger();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const PairRegs& P = R[k % 3];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
          if (!((mask >> t) & 1u)) continue;
          float ag = 0.f, au = 0.f;
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int c = lane + 32 * q;
            ag = dnb(P.g[q], P.sg[q], xf + (size_t)t * XPB + c * 40, ag);
            au = dnb(P.u[q], P.su[q], xf + (size_t)t * XPB + c * 40, au);
          }
          const float g = bf16r(__fmul_rn(warp_sum(ag), alpha1)), uu = bf16r(__fmul_rn(warp_sum(au), alpha1));
          if (lane == 0) hqb(a)[((size_t)t * NSL + a.u_slot[u * 8 + t]) * INTER + i0 + k] = __float2bfloat16_rn(__fmul_rn(siluf_(g), uu));
        }
        if (k == 0) ld_pair(R[0], w13e, s13e, i0 + 3, lane);
      }
    } else {
      // BF16 fused experts [256][1024][2048]: gate rows 0..511, up rows 512..1023; 4 intermediate rows per warp, next row's weights in flight
      const bf16* wg = a.g_up + (size_t)e * 1024 * H;
      uint4 gw[8], uw[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        gw[k] = ldg16(wg + (size_t)i0 * H + (size_t)(lane + 32 * k) * 8);
        uw[k] = ldg16(wg + (size_t)(INTER + i0) * H + (size_t)(lane + 32 * k) * 8);
      }
      for (int idx = tid; idx < TT * (H / 8); idx += 256) {
        const int t = idx / (H / 8), q = idx % (H / 8);
        *reinterpret_cast<uint4*>(xf + (size_t)t * XPB + pb(q * 8)) = *reinterpret_cast<const uint4*>(a.bi + (size_t)t * H + q * 8);
      }
      __syncthreads();
      pdl_trigger();
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        float ag[TT], au[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) ag[t] = au[t] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int c = lane + 32 * j;
#pragma unroll
          for (int t = 0; t < TT; ++t)
            if ((mask >> t) & 1u) {
              ag[t] = dbf(gw[j], xf + (size_t)t * XPB + pb(c * 8), ag[t]);
              au[t] = dbf(uw[j], xf + (size_t)t * XPB + pb(c * 8), au[t]);
            }
        }
        if (k + 1 < 4) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            gw[j] = ldg16(wg + (size_t)(i0 + k + 1) * H + (size_t)(lane + 32 * j) * 8);
            uw[j] = ldg16(wg + (size_t)(INTER + i0 + k + 1) * H + (size_t)(lane + 32 * j) * 8);
          }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t)
          if ((mask >> t) & 1u) {
            const float g = bf16r(warp_sum(ag[t])), uu = bf16r(warp_sum(au[t]));
            if (lane == 0) hqb(a)[((size_t)t * NSL + a.u_slot[u * 8 + t]) * INTER + i0 + k] = __float2bfloat16_rn(__fmul_rn(siluf_(g), uu));
          }
      }
    }
  } else {  // shared expert, BF16 (identical in both modes): 16 intermediate rows per block, two per warp
    const int i0 = ((int)blockIdx.x - nrouted) * 16 + warp * 2;
    const bf16* g0 = a.shg_w + (size_t)i0 * H;
    const bf16* u0 = a.shu_w + (size_t)i0 * H;
    uint4 gw[8], uw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      gw[k] = ldg16(g0 + (size_t)(lane + 32 * k) * 8);
      uw[k] = ldg16(u0 + (size_t)(lane + 32 * k) * 8);
    }
    pdl_wait();
    for (int idx = tid; idx < TT * (H / 8); idx += 256) {
      const int t = idx / (H / 8), q = idx % (H / 8);
      *reinterpret_cast<uint4*>(xf + (size_t)t * XPB + pb(q * 8)) = *reinterpret_cast<const uint4*>(a.bi + (size_t)t * H + q * 8);
    }
    __syncthreads();
    pdl_trigger();
#pragma unroll 1
    for (int r = 0; r < 2; ++r) {  // the two intermediate rows of this warp; the second row's weights are requested while the first is computed
      float ag[TT], au[TT];
#pragma unroll
      for (int t = 0; t < TT; ++t) ag[t] = au[t] = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int c = lane + 32 * k;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
          ag[t] = dbf(gw[k], xf + (size_t)t * XPB + pb(c * 8), ag[t]);
          au[t] = dbf(uw[k], xf + (size_t)t * XPB + pb(c * 8), au[t]);
        }
      }
      if (r == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          gw[k] = ldg16(a.shg_w + (size_t)(i0 + 1) * H + (size_t)(lane + 32 * k) * 8);
          uw[k] = ldg16(a.shu_w + (size_t)(i0 + 1) * H + (size_t)(lane + 32 * k) * 8);
        }
      }
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        const float g = bf16r(warp_sum(ag[t])), uu = bf16r(warp_sum(au[t]));
        if (lane == 0) hqb(a)[((size_t)t * NSL + TOPK) * INTER + i0 + r] = __float2bfloat16_rn(__fmul_rn(bf16r(siluf_(g)), uu));
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------------- down + combine
// The down-GEMV input of (row t, slot sl) is h requantised with the expert's down input scale (NVFP4 experts, slots < 8: A4 codes decoded, exact in
// bf16) or h itself (shared expert, BF16 experts). Every CTA builds all T * 9 rows in smem: 16 elements per thread, h read as bf16 (it is bf16-valued).
template <bool BFE>
__device__ __forceinline__ void build_hs(bf16* hsb, const RMoeArgs& a, const float* s_gs, int T, int tid, int nthr) {
  const bf16* hq = reinterpret_cast<const bf16*>(a.hq);
  for (int idx = tid; idx < T * NSL * 32; idx += nthr) {
    const int row = idx >> 5, g = idx & 31;
    const int t = row / NSL, sl = row - t * NSL;
    const uint4 h0 = *reinterpret_cast<const uint4*>(hq + (size_t)row * INTER + g * 16);
    const uint4 h1 = *reinterpret_cast<const uint4*>(hq + (size_t)row * INTER + g * 16 + 8);
    bf16* dst = hsb + (size_t)row * HQB + pb(g * 16);
    if (BFE || sl == TOPK) {
      *reinterpret_cast<uint4*>(dst) = h0;
      *reinterpret_cast<uint4*>(dst + 8) = h1;
    } else {
      const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
      float v[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[2 * i] = lo_(hw[i]);
        v[2 * i + 1] = hi_(hw[i]);
      }
      uint32_t packed[2];
      uint8_t sb;
      nvfp4_quant_group_codes(v, s_gs[t * 8 + sl], packed, sb);
      const float sa = e4m3_to_f32(sb);
      uint32_t o[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t k0 = (packed[(2 * i) >> 3] >> (4 * ((2 * i) & 7))) & 15u;
        const uint32_t k1 = (packed[(2 * i + 1) >> 3] >> (4 * ((2 * i + 1) & 7))) & 15u;
        const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(e2m1_to_f32(k0), sa)));
        const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(e2m1_to_f32(k1), sa)));
        o[i] = (uint32_t)b0 | ((uint32_t)b1 << 16);
      }
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
    }
  }
}

// final per-row combine (lane 0): ascending-slot weighted sum + shared expert + gate + hyperconnection combine (BF16-expert kernel)
__device__ __forceinline__ void finish_row(const RMoeArgs& a, int t, int r, const float* yw, float ysh) {
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < TOPK; ++j) acc = __fadd_rn(acc, __fmul_rn(yw[t * 8 + j], a.wts[t * 8 + j]));
  const float routed = bf16r(acc);
  const float sg = sigmoidf_(ldbf(a.rlog + (size_t)t * 264 + NE));
  const float o = __fadd_rn(routed, __fmul_rn(sg, ysh));
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float m = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ldbf(a.inj + t * 8 + s), 4.0f)));
    a.Xout[(size_t)t * H4 + s * H + r] = __float2bfloat16_rn(__fadd_rn(ldbf(a.Xm + (size_t)t * H4 + s * H + r), __fmul_rn(o, m)));
  }
}

struct DownRow {
  uint4 w2v[4];
  uint32_t s2v[4];
  uint4 shv[2];
};

// NR (<= 4) rows t0.. against the 16-lane half-warp's expert: the weights are decoded once (e2m1 * block scale, exactly the factor dnb forms) and the
// NR fma chains run side by side. Per row the products, their order and the 4-step butterfly are those of dnb + the shuffle reduction of the T = 1 kernel.
template <int NR>
__device__ __forceinline__ void dn_chunk(const uint4 w, const float s0, const float s1, const bf16* hb, const int t0, const int t1, const int t2, const int t3,
                                         const uint32_t mask, const uint8_t* sl, const float al2, float* ywl, const int c) {
  const int tq[4] = {t0, t1, t2, t3};
  const bf16* xp[NR];
  int slot[NR];
  bool on[NR];
  float acc[NR];
#pragma unroll
  for (int q = 0; q < NR; ++q) {
    on[q] = (mask >> tq[q]) & 1u;
    slot[q] = on[q] ? (int)sl[tq[q]] : 0;
    xp[q] = hb + (size_t)(tq[q] * NSL + slot[q]) * HQB;
    acc[q] = 0.f;
  }
  const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    const float sc = wi < 2 ? s0 : s1;
    float wf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) wf[j] = e2m1_fast((words[wi] >> (4 * j)) & 15u) * sc;
#pragma unroll
    for (int q = 0; q < NR; ++q) {
      const uint4 x = *reinterpret_cast<const uint4*>(xp[q] + 8 * wi);
      const float xv[8] = {lo_(x.x), hi_(x.x), lo_(x.y), hi_(x.y), lo_(x.z), hi_(x.z), lo_(x.w), hi_(x.w)};
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[q] = fmaf(xv[j], wf[j], acc[q]);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1)
#pragma unroll
    for (int q = 0; q < NR; ++q) acc[q] += __shfl_xor_sync(0xffffffffu, acc[q], o);
#pragma unroll
  for (int q = 0; q < NR; ++q)
    if (on[q] && c == 0) ywl[tq[q] * 8 + slot[q]] = bf16r(__fmul_rn(acc[q], al2));
}

// smem: hsb [T * 9][HQB] bf16 | yw [nwarp][64] | s_w [64] | s_gs [64] | s_al2 [64] | s_sg [8] | s_m [32] | s_mask [64] | s_slot [64][8]
size_t dn_smem(int T, int nwarp) {
  return (size_t)T * NSL * HQB * sizeof(bf16) + ((size_t)nwarp * 64 + 64 * 3 + 8 + 32 + 64) * 4 + 64 * 8;
}
size_t dnbf_smem(int T) { return (size_t)T * NSL * HQB * sizeof(bf16) + 8 * 64 * sizeof(float); }
int dn_threads(int T) { return T >= 5 ? 512 : 256; }

template <int TT, bool A16 = false>  // A16: the drafter's NVFP4 weight-only experts (bf16 h, qs[e * 4 + 3] = the expert's global scale)
__global__ void __launch_bounds__(512, 1) rmoe_down_nv_kernel(const RMoeArgs a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nthr = blockDim.x, nwarp = nthr >> 5;
  bf16* hsb = reinterpret_cast<bf16*>(smem_raw);
  float* yw = reinterpret_cast<float*>(hsb + (size_t)TT * NSL * HQB);
  float* s_w = yw + nwarp * 64;
  float* s_gs = s_w + 64;
  float* s_al2 = s_gs + 64;
  float* s_sg = s_al2 + 64;
  float* s_m = s_sg + 8;
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(s_m + 32);
  uint8_t* s_slot = reinterpret_cast<uint8_t*>(s_mask + 64);
  const int half = lane >> 4, c = lane & 15;
  const int gw = blockIdx.x * nwarp + warp, nw = gridDim.x * nwarp;
  // PDL: the union (n_u, u_exp, ...), the routing and the router logits were produced before the gate / up kernel and are complete by now (every CTA of the
  // gate / up kernel passed its griddepcontrol.wait before this kernel could start), so the expert weights and these tables are requested before waiting
  // for h of the previous kernel
  const int nu = *a.n_u;
  const int ng = (nu + 7) >> 3;
  const int nrw = gw < H ? (H - gw + nw - 1) / nw : 0;
  const int total = nrw * ng;
  auto load = [&](DownRow& R, int i) {
    const int m = i / ng, g = i % ng;
    const int r = gw + m * nw;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int u = g * 8 + 2 * j + half;
      if (u < nu) {
        const int e = a.u_exp[u];
        R.w2v[j] = ldg16(a.w2 + ((size_t)e * H + r) * (INTER / 2) + c * 16);
        R.s2v[j] = ldg_u16(a.s2 + ((size_t)e * H + r) * (INTER / 16) + c * 2);
      } else {
        R.w2v[j] = make_uint4(0, 0, 0, 0);
        R.s2v[j] = 0;
      }
    }
    if (g == ng - 1) {
#pragma unroll
      for (int k = 0; k < 2; ++k) R.shv[k] = ldg16(a.shd_w + (size_t)r * INTER + (size_t)(lane + 32 * k) * 8);
    }
  };
  DownRow cur, nxt;
  if (total > 0) load(cur, 0);
  for (int i = tid; i < nu; i += nthr) {
    s_mask[i] = a.u_mask[i];
    s_al2[i] = a.qs[a.u_exp[i] * 4 + 3];
  }
  for (int i = tid; i < nu * 8; i += nthr) s_slot[i] = (uint8_t)a.u_slot[i];
  if (tid < TT * 8) {
    s_w[tid] = a.wts[tid];
    s_gs[tid] = a.qs[a.ids[tid] * 4 + 2];
  }
  if (tid < TT) s_sg[tid] = sigmoidf_(ldbf(a.rlog + (size_t)tid * 264 + NE));
  if (tid < TT * 4) s_m[tid] = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ldbf(a.inj + (tid >> 2) * 8 + (tid & 3)), 4.0f)));
  __syncthreads();  // s_gs is read by every thread of build_hs
  pdl_wait();
  build_hs<A16>(hsb, a, s_gs, TT, tid, nthr);
  __syncthreads();
  pdl_trigger();
  const int mt = lane >> 2, ms = lane & 3;  // finish: lane = (row mt, stream ms)
  float* ywl = yw + warp * 64;
  for (int i = 0; i < total; ++i) {
    if (i + 1 < total) load(nxt, i + 1);
    const int m = i / ng, g = i % ng;
    const int r = gw + m * nw;
    float xm = 0.f;
    if (g == ng - 1 && mt < TT) xm = ldbf(a.Xm + (size_t)mt * H4 + ms * H + r);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ub = g * 8 + 2 * j;  // the pair of experts of this j (one per half-warp): rows chosen by neither need no dot
      uint32_t rem = (ub < nu ? s_mask[ub] : 0u) | (ub + 1 < nu ? s_mask[ub + 1] : 0u);
      if (!rem) continue;
      const int u = ub + half;
      const int uc = u < nu ? u : 0;
      const uint32_t mask = u < nu ? s_mask[uc] : 0u;
      const float al2 = s_al2[uc];
      const uint8_t* sl = s_slot + uc * 8;
      const float s0 = e4m3_to_f32((uint8_t)(cur.s2v[j] & 0xff)), s1 = e4m3_to_f32((uint8_t)(cur.s2v[j] >> 8));
      const bf16* hb = hsb + c * 40;
      while (rem) {
        const int t0 = __ffs(rem) - 1;
        rem &= rem - 1;
        int t1 = 0, t2 = 0, t3 = 0, n = 1;
        if (rem) {
          t1 = __ffs(rem) - 1;
          rem &= rem - 1;
          n = 2;
        }
        if (rem) {
          t2 = __ffs(rem) - 1;
          rem &= rem - 1;
          n = 3;
        }
        if (rem) {
          t3 = __ffs(rem) - 1;
          rem &= rem - 1;
          n = 4;
        }
        switch (n) {
          case 1: dn_chunk<1>(cur.w2v[j], s0, s1, hb, t0, t1, t2, t3, mask, sl, al2, ywl, c); break;
          case 2: dn_chunk<2>(cur.w2v[j], s0, s1, hb, t0, t1, t2, t3, mask, sl, al2, ywl, c); break;
          case 3: dn_chunk<3>(cur.w2v[j], s0, s1, hb, t0, t1, t2, t3, mask, sl, al2, ywl, c); break;
          default: dn_chunk<4>(cur.w2v[j], s0, s1, hb, t0, t1, t2, t3, mask, sl, al2, ywl, c); break;
        }
      }
    }
    if (g == ng - 1) {
      __syncwarp();
      float ash[TT];
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        ash[t] = dbf(cur.shv[0], hsb + (size_t)(t * NSL + TOPK) * HQB + pb(lane * 8), 0.f);
        ash[t] = dbf(cur.shv[1], hsb + (size_t)(t * NSL + TOPK) * HQB + pb((lane + 32) * 8), ash[t]);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) ash[t] += __shfl_xor_sync(0xffffffffu, ash[t], o);
      // every lane holds every row's shared-expert result (the butterfly is symmetric); lane (mt, ms) finishes stream ms of row mt
      float ysh = 0.f;
#pragma unroll
      for (int t = 0; t < TT; ++t)
        if (t == mt) ysh = bf16r(ash[t]);
      if (mt < TT) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TOPK; ++j) acc = __fadd_rn(acc, __fmul_rn(ywl[mt * 8 + j], s_w[mt * 8 + j]));
        const float routed = bf16r(acc);
        const float o = __fadd_rn(routed, __fmul_rn(s_sg[mt], ysh));
        a.Xout[(size_t)mt * H4 + ms * H + r] = __float2bfloat16_rn(__fadd_rn(xm, __fmul_rn(o, s_m[mt * 4 + ms])));
      }
      __syncwarp();
    }
    cur = nxt;
  }
}

__global__ void __launch_bounds__(256, 1) rmoe_down_bf_kernel(const RMoeArgs a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* hsb = reinterpret_cast<bf16*>(smem_raw);
  float* yw = reinterpret_cast<float*>(hsb + (size_t)a.T * NSL * HQB);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gw = blockIdx.x * 8 + warp, nw = gridDim.x * 8;
  pdl_wait();
  const int nu = *a.n_u;
  build_hs<true>(hsb, a, nullptr, a.T, tid, 256);
  __syncthreads();
  pdl_trigger();
  for (int r = gw; r < H; r += nw) {
    uint4 shv[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) shv[k] = ldg16(a.shd_w + (size_t)r * INTER + (size_t)(lane + 32 * k) * 8);
    for (int u0 = 0; u0 < nu; u0 += 4) {
      uint4 w[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (u0 + j < nu) {
          const int e = a.u_exp[u0 + j];
#pragma unroll
          for (int k = 0; k < 2; ++k) w[j][k] = ldg16(a.g_down + ((size_t)e * H + r) * INTER + (size_t)(lane + 32 * k) * 8);
        }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (u0 + j >= nu) continue;
        const uint32_t mask = a.u_mask[u0 + j];
        for (int t = 0; t < a.T; ++t) {
          if (!((mask >> t) & 1u)) continue;
          const int slot = a.u_slot[(u0 + j) * 8 + t];
          float ash = 0.f;
#pragma unroll
          for (int k = 0; k < 2; ++k) ash = dbf(w[j][k], hsb + (size_t)(t * NSL + slot) * HQB + pb((lane + 32 * k) * 8), ash);
          const float o = bf16r(warp_sum(ash));
          if (lane == 0) yw[warp * 64 + t * 8 + slot] = o;
        }
      }
    }
    __syncwarp();
    for (int t = 0; t < a.T; ++t) {
      float ash = 0.f;
#pragma unroll
      for (int k = 0; k < 2; ++k) ash = dbf(shv[k], hsb + (size_t)(t * NSL + TOPK) * HQB + pb((lane + 32 * k) * 8), ash);
      const float ysh = bf16r(warp_sum(ash));
      if (lane == 0) finish_row(a, t, r, yw + warp * 64, ysh);
    }
    __syncwarp();
  }
}

size_t gu_smem(int T) { return (size_t)T * XPB * sizeof(bf16); }
int sms() {
  static int n = 0;
  if (!n && cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) n = 48;
  return n;
}
template <class K>
void set_smem(K k, size_t bytes) {
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) throw std::runtime_error("rmoe: smem attribute");
}
int down_blocks(const void* k, int threads, size_t smem) {
  static std::map<std::tuple<const void*, int, size_t>, int> cache;
  auto key = std::make_tuple(k, threads, smem);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  int nb = 1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, threads, smem) != cudaSuccess || nb < 1) nb = 1;
  return cache[key] = nb * sms();
}
template <int TT, bool A16>
void launch_dn(const RMoeArgs& a, cudaStream_t s) {
  const int thr = dn_threads(TT);
  const size_t smem = dn_smem(TT, thr / 32);
  launch_pdl(rmoe_down_nv_kernel<TT, A16>, dim3(down_blocks((const void*)rmoe_down_nv_kernel<TT, A16>, thr, smem)), dim3(thr), smem, s, a);
}
template <bool A16>
void launch_dn_t(const RMoeArgs& a, cudaStream_t s) {
  switch (a.T) {
    case 1: return launch_dn<1, A16>(a, s);
    case 2: return launch_dn<2, A16>(a, s);
    case 3: return launch_dn<3, A16>(a, s);
    case 4: return launch_dn<4, A16>(a, s);
    case 5: return launch_dn<5, A16>(a, s);
    case 6: return launch_dn<6, A16>(a, s);
    case 7: return launch_dn<7, A16>(a, s);
    case 8: return launch_dn<8, A16>(a, s);
  }
  throw std::runtime_error("rmoe_down_combine: T must be 1..8");
}
}  // namespace

void rmoe_topk(const RMoeArgs& a, cudaStream_t s) {
  launch_pdl(rmoe_topk_kernel, dim3(a.T), dim3(256), 0, s, a.rlog, a.ids, a.wts, a.T, a.u_exp, a.u_mask, a.u_slot, a.n_u);
}
template <bool BFE, int TT, bool W4 = false>
void launch_gu(const RMoeArgs& a, cudaStream_t s) {
  launch_pdl(rmoe_gate_up_kernel<BFE, TT, W4>, dim3(TT * TOPK * 16 + 32), dim3(256), gu_smem(TT), s, a);
}
template <bool BFE, bool W4 = false>
void launch_gu_t(const RMoeArgs& a, cudaStream_t s) {
  switch (a.T) {
    case 1: return launch_gu<BFE, 1, W4>(a, s);
    case 2: return launch_gu<BFE, 2, W4>(a, s);
    case 3: return launch_gu<BFE, 3, W4>(a, s);
    case 4: return launch_gu<BFE, 4, W4>(a, s);
    case 5: return launch_gu<BFE, 5, W4>(a, s);
    case 6: return launch_gu<BFE, 6, W4>(a, s);
    case 7: return launch_gu<BFE, 7, W4>(a, s);
    case 8: return launch_gu<BFE, 8, W4>(a, s);
  }
  throw std::runtime_error("rmoe_gate_up: T must be 1..8");
}
void rmoe_gate_up(const RMoeArgs& a, cudaStream_t s) {
  if (tc_rows_on() && tc_try_rmoe_gate_up(a, s)) return;  // TC1
  if (a.bf16_experts && a.fp4_experts) launch_gu_t<true, true>(a, s);
  else if (a.bf16_experts) launch_gu_t<true>(a, s);
  else launch_gu_t<false>(a, s);
}
void rmoe_down_combine(const RMoeArgs& a, cudaStream_t s) {
  if (tc_rows_on() && tc_try_rmoe_down(a, s)) return;  // TC1
  if (a.bf16_experts && a.fp4_experts) return launch_dn_t<true>(a, s);
  if (a.bf16_experts) {
    const size_t smem = dnbf_smem(a.T);
    launch_pdl(rmoe_down_bf_kernel, dim3(down_blocks((const void*)rmoe_down_bf_kernel, 256, smem)), dim3(256), smem, s, a);
    return;
  }
  return launch_dn_t<false>(a, s);
}
template <bool BFE, int TT, bool W4>
void warm_gu() {
  set_smem(rmoe_gate_up_kernel<BFE, TT, W4>, gu_smem(TT));
}
template <bool BFE, bool W4 = false>
void warm_gu_t() {
  warm_gu<BFE, 1, W4>();
  warm_gu<BFE, 2, W4>();
  warm_gu<BFE, 3, W4>();
  warm_gu<BFE, 4, W4>();
  warm_gu<BFE, 5, W4>();
  warm_gu<BFE, 6, W4>();
  warm_gu<BFE, 7, W4>();
  warm_gu<BFE, 8, W4>();
}
template <int TT, bool A16 = false>
void warm_dn() {
  const int thr = dn_threads(TT);
  const size_t smem = dn_smem(TT, thr / 32);
  set_smem(rmoe_down_nv_kernel<TT, A16>, smem);
  down_blocks((const void*)rmoe_down_nv_kernel<TT, A16>, thr, smem);  // the occupancy query is primed outside any stream capture
}
void rmoe_warm() {
  sms();
  warm_gu_t<false>();
  warm_gu_t<true>();
  warm_gu_t<true, true>();
  warm_dn<1>();
  warm_dn<2>();
  warm_dn<3>();
  warm_dn<4>();
  warm_dn<5>();
  warm_dn<6>();
  warm_dn<7>();
  warm_dn<8>();
  warm_dn<1, true>();
  warm_dn<2, true>();
  warm_dn<3, true>();
  warm_dn<4, true>();
  warm_dn<5, true>();
  warm_dn<6, true>();
  warm_dn<7, true>();
  warm_dn<8, true>();
  set_smem(rmoe_down_bf_kernel, dnbf_smem(8));  // TC2: the CUDA-core kernels stay at 8 rows (the drafters / TC off); TMAX 16 is the TC kernels' budget
  for (int T = 1; T <= 8; ++T) down_blocks((const void*)rmoe_down_bf_kernel, 256, dnbf_smem(T));
}


// ------------------------------------------------------------------------------------------------------------------------- DQ: drafter quantiser
// BF16 [E][per_expert] -> NVFP4 weight-only (W4A16): codes u8 [E][per_expert / 2], e4m3 block scales per 16 k [E][per_expert / 16], one f32 global scale per
// expert (gs = amax / (6 * 448); the dequantised value is e2m1 * e4m3(scale) * gs). Written once at load, for the drafter only (never the main model).
__global__ void dq_amax_kernel(const bf16* w, long per_expert, unsigned* amax_bits) {
  const int e = blockIdx.y;
  float am = 0.f;
  const bf16* we = w + (size_t)e * per_expert;
  for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < per_expert; i += (long)gridDim.x * blockDim.x) am = fmaxf(am, fabsf(__bfloat162float(we[i])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  if ((threadIdx.x & 31) == 0) atomicMax(amax_bits + e, __float_as_uint(am));  // non-negative floats order as their bits
}
__global__ void dq_fp4_kernel(const bf16* w, long per_expert, const unsigned* amax_bits, uint8_t* q, uint8_t* sc, float* gs_out, int gs_slot) {
  const int e = blockIdx.y;
  const float gs = fmaxf(__uint_as_float(amax_bits[e]) / (6.f * 448.f), 1e-30f);
  if (blockIdx.x == 0 && threadIdx.x == 0) gs_out[e * 4 + gs_slot] = gs;
  const long ng = per_expert / 16;
  for (long g = (long)blockIdx.x * blockDim.x + threadIdx.x; g < ng; g += (long)gridDim.x * blockDim.x) {
    const bf16* src = w + (size_t)e * per_expert + g * 16;
    float v[16];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = __bfloat162float(src[i]);
      am = fmaxf(am, fabsf(v[i]));
    }
    const uint8_t sb = (uint8_t)__nv_cvt_float_to_fp8(am / 6.f / gs, __NV_SATFINITE, __NV_E4M3);
    const float sdec = e4m3_to_f32(sb) * gs;
    const float inv = sdec > 0.f ? 1.f / sdec : 0.f;
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float x0 = fminf(fmaxf(v[2 * i] * inv, -6.f), 6.f), x1 = fminf(fmaxf(v[2 * i + 1] * inv, -6.f), 6.f);
      const uint32_t byte = e2m1_code_rne(x0) | (e2m1_code_rne(x1) << 4);
      if (i < 4) lo |= byte << (8 * i);
      else hi |= byte << (8 * (i - 4));
    }
    const size_t o = (size_t)e * (per_expert / 2) + g * 8;
    *reinterpret_cast<uint2*>(q + o) = make_uint2(lo, hi);
    sc[(size_t)e * ng + g] = sb;
  }
}
void rmoe_quant_fp4(const bf16* w, int E, long per_expert, uint8_t* q, uint8_t* sc, float* gs_out, int gs_slot, cudaStream_t s) {
  unsigned* amax = nullptr;
  if (cudaMalloc(&amax, E * sizeof(unsigned)) != cudaSuccess) throw std::runtime_error("rmoe_quant_fp4: alloc");
  if (cudaMemsetAsync(amax, 0, E * sizeof(unsigned), s) != cudaSuccess) {
    cudaFree(amax);
    throw std::runtime_error("rmoe_quant_fp4: memset");
  }
  dq_amax_kernel<<<dim3(64, E), 256, 0, s>>>(w, per_expert, amax);
  dq_fp4_kernel<<<dim3(256, E), 256, 0, s>>>(w, per_expert, amax, q, sc, gs_out, gs_slot);
  cudaStreamSynchronize(s);
  cudaFree(amax);
  if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("rmoe_quant_fp4: kernel failed");
}

}  // namespace q4m
