// Multi-row union MoE for qwen4_moe (verify pass and MTP drafter), specialised from fast_moe.cu. T rows route independently (top-8 of 256, ascending
// ids); the union of the selected experts is read once and every row that selected an expert is multiplied against it, so the weight traffic is
// that of the union, not of T rows.
//   rmoe_topk          one block per row: softmax + top-8 (the T = 1 kernel)
//   rmoe_union         one block: unique experts, the mask of the rows that chose each and the slot (rank in the row's ascending list)
//   rmoe_gate_up       routed units (expert x part) and the BF16 shared expert; per (row, slot) h = bf16(silu(g) * u)
//   rmoe_requant       h -> the down-GEMV input: NVFP4 experts: A4 quantisation (decoded, exact in bf16); BF16 experts: copy
//   rmoe_down_combine  per output row: every unique expert's down dot for every row that chose it, then per row the ascending-slot weighted sum,
//                      the shared expert, the shared gate and the hyperconnection combine -> next residual state
// Per row, with NVFP4 experts, every product and reduction is that of the T = 1 kernels (bitwise equal); the smem activations are the same
// values stored as bf16 (A4-decoded values and bf16 activations are exactly representable).
#include <cstdio>
#include <map>
#include <utility>
#include <stdexcept>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/spec.hpp"

namespace q4m {
namespace {
constexpr int NSL = TOPK + 1;
constexpr int XPB = H + H / 32 * 8;           // padded bf16 activation row (2560)
constexpr int HQB = INTER + INTER / 32 * 8;   // padded bf16 intermediate row (576)

__device__ __forceinline__ int pb(int k) { return k + (k >> 5) * 8; }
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
__global__ void __launch_bounds__(256) rmoe_topk_kernel(const bf16* rlog_all, int32_t* ids_all, float* wts_all) {
  __shared__ float red[32];
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ int sel_i[TOPK];
  __shared__ float sel_v[TOPK];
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
  }
}

__global__ void rmoe_union_kernel(const int32_t* ids, int T, int32_t* u_exp, uint32_t* u_mask, int8_t* u_slot, int32_t* n_u) {
  pdl_wait();
  if (threadIdx.x != 0) return;
  int n = 0;
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < TOPK; ++j) {
      const int e = ids[t * 8 + j];
      int u = 0;
      while (u < n && u_exp[u] != e) ++u;
      if (u == n) {
        u_exp[n] = e;
        u_mask[n] = 0;
        ++n;
      }
      u_mask[u] |= 1u << t;
      u_slot[u * 8 + t] = (int8_t)j;
    }
  *n_u = n;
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

template <bool BFE, int TT>
__global__ void __launch_bounds__(256, BFE ? 1 : 2) rmoe_gate_up_kernel(const RMoeArgs a) {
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
          if (lane == 0) a.hq[((size_t)t * NSL + a.u_slot[u * 8 + t]) * INTER + i0 + k] = bf16r(__fmul_rn(siluf_(g), uu));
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
            if (lane == 0) a.hq[((size_t)t * NSL + a.u_slot[u * 8 + t]) * INTER + i0 + k] = bf16r(__fmul_rn(siluf_(g), uu));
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
        if (lane == 0) a.hq[((size_t)t * NSL + TOPK) * INTER + i0 + r] = bf16r(__fmul_rn(bf16r(siluf_(g)), uu));
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------------- requant
// grid (T, 9) x 32 threads: slot j < 8: A4 requantisation of h with the expert's down input scale (NVFP4) or a plain copy (BF16 experts); slot 8: copy
template <bool BFE>
__global__ void __launch_bounds__(32) rmoe_requant_kernel(const RMoeArgs a) {
  const int t = blockIdx.x, sl = blockIdx.y, g = threadIdx.x;
  pdl_wait();
  const float* hq = a.hq + ((size_t)t * NSL + sl) * INTER;
  bf16* hd = a.hd + ((size_t)t * NSL + sl) * INTER;
  float v[16];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 f = *reinterpret_cast<const float4*>(hq + g * 16 + 4 * q);
    v[4 * q] = f.x;
    v[4 * q + 1] = f.y;
    v[4 * q + 2] = f.z;
    v[4 * q + 3] = f.w;
  }
  if (BFE || sl == TOPK) {
#pragma unroll
    for (int j = 0; j < 16; ++j) hd[g * 16 + j] = __float2bfloat16_rn(v[j]);
  } else {
    uint32_t packed[2];
    uint8_t sb;
    nvfp4_quant_group_codes(v, a.qs[a.ids[t * 8 + sl] * 4 + 2], packed, sb);
    const float sa = e4m3_to_f32(sb);
#pragma unroll
    for (int j = 0; j < 16; ++j) hd[g * 16 + j] = __float2bfloat16_rn(__fmul_rn(e2m1_to_f32((packed[j >> 3] >> (4 * (j & 7))) & 15u), sa));
  }
  pdl_trigger();
}

// ------------------------------------------------------------------------------------------------------------------------- down + combine
__device__ __forceinline__ void load_hs(bf16* hsb, const bf16* hd, int T, int tid) {
  for (int idx = tid; idx < T * NSL * (INTER / 8); idx += 256) {
    const int row = idx / (INTER / 8), q = idx % (INTER / 8);
    *reinterpret_cast<uint4*>(hsb + (size_t)row * HQB + pb(q * 8)) = *reinterpret_cast<const uint4*>(hd + (size_t)row * INTER + q * 8);
  }
}

// final per-row combine (lane 0): ascending-slot weighted sum + shared expert + gate + hyperconnection combine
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

__global__ void __launch_bounds__(256, 1) rmoe_down_nv_kernel(const RMoeArgs a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* hsb = reinterpret_cast<bf16*>(smem_raw);                       // [T*9][HQB]
  float* yw = reinterpret_cast<float*>(hsb + (size_t)a.T * NSL * HQB);  // [8 warps][64]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, c = lane & 15;
  const int gw = blockIdx.x * 8 + warp, nw = gridDim.x * 8;
  // PDL: the union (n_u, u_exp) was produced two kernels back and is complete by now (the previous kernel waited for it before it triggered), so the
  // expert weights are requested before waiting for the requantised h of the previous kernel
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
  DownRow cur, nxt, nxt2;  // two groups of weights in flight while the current one is computed
  if (total > 0) load(cur, 0);
  if (total > 1) load(nxt, 1);
  pdl_wait();
  load_hs(hsb, a.hd, a.T, tid);
  __syncthreads();
  pdl_trigger();
  for (int i = 0; i < total; ++i) {
    if (i + 2 < total) load(nxt2, i + 2);
    const int m = i / ng, g = i % ng;
    const int r = gw + m * nw;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int u = g * 8 + 2 * j + half;
      const bool valid = u < nu;
      const int uc = valid ? u : 0;
      const uint32_t mask = valid ? a.u_mask[uc] : 0u;
      const float al2 = a.qs[a.u_exp[uc] * 4 + 3];
      const int ub = g * 8 + 2 * j;  // the pair of experts of this j (one per half-warp): rows chosen by neither need no dot
      const uint32_t mpair = (ub < nu ? a.u_mask[ub] : 0u) | (ub + 1 < nu ? a.u_mask[ub + 1] : 0u);
      for (int t = 0; t < a.T; ++t) {
        if (!((mpair >> t) & 1u)) continue;
        const bool on = (mask >> t) & 1u;
        const int slot = on ? (int)a.u_slot[uc * 8 + t] : 0;
        float acc = dnb(cur.w2v[j], cur.s2v[j], hsb + (size_t)(t * NSL + slot) * HQB + c * 40, 0.f);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (on && c == 0) yw[warp * 64 + t * 8 + slot] = bf16r(__fmul_rn(acc, al2));
      }
    }
    if (g == ng - 1) {
      __syncwarp();
      for (int t = 0; t < a.T; ++t) {
        float ash = 0.f;
#pragma unroll
        for (int k = 0; k < 2; ++k) ash = dbf(cur.shv[k], hsb + (size_t)(t * NSL + TOPK) * HQB + pb((lane + 32 * k) * 8), ash);
        const float ysh = bf16r(warp_sum(ash));
        if (lane == 0) finish_row(a, t, r, yw + warp * 64, ysh);
      }
      __syncwarp();
    }
    cur = nxt;
    nxt = nxt2;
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
  load_hs(hsb, a.hd, a.T, tid);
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
size_t dn_smem(int T) { return (size_t)T * NSL * HQB * sizeof(bf16) + 8 * 64 * sizeof(float); }
int sms() {
  static int n = 0;
  if (!n && cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) n = 48;
  return n;
}
template <class K>
void set_smem(K k, size_t bytes) {
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) throw std::runtime_error("rmoe: smem attribute");
}
int down_blocks(const void* k, size_t smem) {
  static std::map<std::pair<const void*, size_t>, int> cache;
  auto key = std::make_pair(k, smem);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  int nb = 1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 256, smem) != cudaSuccess || nb < 1) nb = 1;
  return cache[key] = nb * sms();
}
}  // namespace

void rmoe_topk(const RMoeArgs& a, cudaStream_t s) { launch_pdl(rmoe_topk_kernel, dim3(a.T), dim3(256), 0, s, a.rlog, a.ids, a.wts); }
void rmoe_union(const RMoeArgs& a, cudaStream_t s) { launch_pdl(rmoe_union_kernel, dim3(1), dim3(32), 0, s, (const int32_t*)a.ids, a.T, a.u_exp, a.u_mask, a.u_slot, a.n_u); }
template <bool BFE, int TT>
void launch_gu(const RMoeArgs& a, cudaStream_t s) {
  launch_pdl(rmoe_gate_up_kernel<BFE, TT>, dim3(TT * TOPK * 16 + 32), dim3(256), gu_smem(TT), s, a);
}
template <bool BFE>
void launch_gu_t(const RMoeArgs& a, cudaStream_t s) {
  switch (a.T) {
    case 1: return launch_gu<BFE, 1>(a, s);
    case 2: return launch_gu<BFE, 2>(a, s);
    case 3: return launch_gu<BFE, 3>(a, s);
    case 4: return launch_gu<BFE, 4>(a, s);
    case 5: return launch_gu<BFE, 5>(a, s);
    case 6: return launch_gu<BFE, 6>(a, s);
    case 7: return launch_gu<BFE, 7>(a, s);
    case 8: return launch_gu<BFE, 8>(a, s);
  }
  throw std::runtime_error("rmoe_gate_up: T must be 1..8");
}
void rmoe_gate_up(const RMoeArgs& a, cudaStream_t s) {
  if (a.bf16_experts) launch_gu_t<true>(a, s);
  else launch_gu_t<false>(a, s);
}
void rmoe_requant(const RMoeArgs& a, cudaStream_t s) {
  if (a.bf16_experts) launch_pdl(rmoe_requant_kernel<true>, dim3(a.T, NSL), dim3(32), 0, s, a);
  else launch_pdl(rmoe_requant_kernel<false>, dim3(a.T, NSL), dim3(32), 0, s, a);
}
void rmoe_down_combine(const RMoeArgs& a, cudaStream_t s) {
  const size_t smem = dn_smem(a.T);
  if (a.bf16_experts) launch_pdl(rmoe_down_bf_kernel, dim3(down_blocks((const void*)rmoe_down_bf_kernel, smem)), dim3(256), smem, s, a);
  else launch_pdl(rmoe_down_nv_kernel, dim3(down_blocks((const void*)rmoe_down_nv_kernel, smem)), dim3(256), smem, s, a);
}
template <bool BFE, int TT>
void warm_gu() {
  set_smem(rmoe_gate_up_kernel<BFE, TT>, gu_smem(TT));
}
template <bool BFE>
void warm_gu_t() {
  warm_gu<BFE, 1>();
  warm_gu<BFE, 2>();
  warm_gu<BFE, 3>();
  warm_gu<BFE, 4>();
  warm_gu<BFE, 5>();
  warm_gu<BFE, 6>();
  warm_gu<BFE, 7>();
  warm_gu<BFE, 8>();
}
void rmoe_warm() {
  sms();
  warm_gu_t<false>();
  warm_gu_t<true>();
  set_smem(rmoe_down_nv_kernel, dn_smem(TMAX));
  set_smem(rmoe_down_bf_kernel, dn_smem(TMAX));
  // occupancy depends on the smem size of each T: prime the queries outside any stream capture
  for (int T = 1; T <= TMAX; ++T) {
    down_blocks((const void*)rmoe_down_nv_kernel, dn_smem(T));
    down_blocks((const void*)rmoe_down_bf_kernel, dn_smem(T));
  }
}

}  // namespace q4m
